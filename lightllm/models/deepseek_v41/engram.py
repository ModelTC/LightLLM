"""V4.1 conditional memory, following DeepSeek's MIT-licensed inference/engram.py."""

import ctypes
import math
import mmap
import os
from contextlib import nullcontext
from filelock import FileLock
import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from lightllm.common.basemodel.layer_weights.meta_weights.base_weight import BaseWeightTpl
from lightllm.distributed.communication_op import all_reduce
from lightllm.utils.cuda_host_memory import register_cpu_tensor_storage
from lightllm.utils.log_utils import init_logger
from lightllm.utils.dist_utils import get_current_device_id, get_dp_size, get_node_world_size
from lightllm.utils.shm_utils import create_or_link_shm, get_service_shm_name

logger = init_logger(__name__)
ENGRAM_PREFILL_CHUNK_ROWS = 2048
ENGRAM_PREFILL_PREFETCH_MAX_ROWS = 16384
ENGRAM_GATHER_MAX_CTAS = 16
ENGRAM_GATHER_ROWS_PER_STEP = 8
ENGRAM_GATHER_SORT_MIN_ROWS = 4096
ENGRAM_GATHER_SORT_ENV = "LIGHTLLM_ENGRAM_GATHER_SORT"
ENGRAM_NUMA_MIN_FREE_GIB = 420.0
_MPOL_BIND = 2
_SYS_MBIND_BY_ARCH = {"x86_64": 237, "aarch64": 235}


def get_engram_prefill_prefetch_max_rows() -> int:
    raw = os.getenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", "").strip()
    if not raw:
        return ENGRAM_PREFILL_PREFETCH_MAX_ROWS
    value = int(raw)
    if value < 0:
        raise ValueError(f"LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS must be >= 0, got {raw!r}")
    return value


def get_engram_gather_max_ctas() -> int:
    raw = os.getenv("LIGHTLLM_ENGRAM_GATHER_MAX_CTAS", "").strip()
    if not raw:
        return ENGRAM_GATHER_MAX_CTAS
    value = int(raw)
    if value < 0:
        raise ValueError(f"LIGHTLLM_ENGRAM_GATHER_MAX_CTAS must be >= 0, got {raw!r}")
    return value


def _is_engram_gather_sort_enabled() -> bool:
    raw = os.getenv(ENGRAM_GATHER_SORT_ENV)
    if raw is None or raw.strip() == "":
        return True
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{ENGRAM_GATHER_SORT_ENV} must be boolean (0/1/true/false), got {raw!r}")


def _is_engram_numa_local_shm_enabled() -> bool:
    raw = os.getenv("LIGHTLLM_ENGRAM_NUMA_LOCAL_SHM", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _get_engram_numa_min_free_bytes() -> int:
    raw = os.getenv("LIGHTLLM_ENGRAM_NUMA_MIN_FREE_GIB", "").strip()
    gib = ENGRAM_NUMA_MIN_FREE_GIB if not raw else float(raw)
    if gib < 0.0:
        raise ValueError(f"LIGHTLLM_ENGRAM_NUMA_MIN_FREE_GIB must be >= 0, got {raw!r}")
    return int(gib * (1024 ** 3))


def _get_online_numa_nodes() -> list[int]:
    try:
        with open("/sys/devices/system/node/online", "r", encoding="utf-8") as f:
            spec = f.read().strip()
    except OSError:
        return []
    nodes: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            nodes.extend(range(int(lo), int(hi) + 1))
        else:
            nodes.append(int(part))
    return sorted(set(nodes))


def _detect_local_gpu_numa_node() -> int | None:
    override = os.getenv("LIGHTLLM_ENGRAM_NUMA_NODE", "").strip()
    if override:
        val = int(override)
        if val < 0:
            raise ValueError(f"LIGHTLLM_ENGRAM_NUMA_NODE must be >= 0, got {override!r}")
        return val
    nodes = _get_online_numa_nodes()
    # Restrict NUMA-local Engram replicas strictly to 2-socket hosts so 4+ socket machines
    # do not silently allocate 4x+ copies of the 188.8 GiB tables.
    if len(nodes) != 2:
        return None
    try:
        device_id = int(get_current_device_id())
    except Exception:
        device_id = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    # Resolve physical GPU index through CUDA_VISIBLE_DEVICES when set.
    phys_gpu = device_id
    vis = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        entries = [e.strip() for e in vis.split(",") if e.strip()]
        if 0 <= device_id < len(entries) and entries[device_id].isdigit():
            phys_gpu = int(entries[device_id])
    # Try PCI sysfs lookup via pynvml if available.
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_gpu)
            pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
            bus_id = pci_info.busId.decode("utf-8") if isinstance(pci_info.busId, bytes) else str(pci_info.busId)
            bus_id = bus_id.lower()
            if len(bus_id) == 16 and bus_id.startswith("00000000:"):
                bus_id = bus_id[4:]
            with open(f"/sys/bus/pci/devices/{bus_id}/numa_node", "r", encoding="utf-8") as f:
                numa = int(f.read().strip())
            if numa in nodes:
                return numa
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    # Fallback: split node ranks evenly across online NUMA sockets (e.g. 0..3 -> numa0, 4..7 -> numa1).
    try:
        world = max(1, int(get_node_world_size()))
    except Exception:
        world = max(1, torch.cuda.device_count() if torch.cuda.is_available() else 1)
    idx = min(len(nodes) - 1, (max(0, device_id) * len(nodes)) // max(1, world))
    return nodes[idx]


def _mbind_memory(addr: int, size: int, numa_node: int) -> bool:
    sys_mbind = _SYS_MBIND_BY_ARCH.get(os.uname().machine)
    if sys_mbind is None:
        logger.warning("Unsupported architecture %s for Engram NUMA mbind", os.uname().machine)
        return False
    if numa_node < 0 or numa_node >= 64:
        logger.warning("Engram NUMA node %d out of 64-node mbind range", numa_node)
        return False
    page_size = os.sysconf("SC_PAGE_SIZE")
    aligned_size = ((size + page_size - 1) // page_size) * page_size
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        nodemask = ctypes.c_ulong(1 << numa_node)
        libc.syscall.restype = ctypes.c_long
        ret = libc.syscall(
            ctypes.c_long(sys_mbind),
            ctypes.c_void_p(addr),
            ctypes.c_ulong(aligned_size),
            ctypes.c_int(_MPOL_BIND),
            ctypes.byref(nodemask),
            ctypes.c_ulong(ctypes.sizeof(nodemask) * 8 + 1),
            ctypes.c_uint(0),
        )
        if ret != 0:
            logger.warning(
                "mbind(MPOL_BIND, node=%d) failed for Engram shm (errno=%d); falling back",
                numa_node,
                ctypes.get_errno(),
            )
            return False
        return True
    except Exception as exc:
        logger.warning("mbind(MPOL_BIND, node=%d) failed for Engram shm: %s", numa_node, exc)
        return False


def _probe_mbind_supported(numa_node: int) -> bool:
    page_size = os.sysconf("SC_PAGE_SIZE")
    probe = mmap.mmap(-1, page_size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        buf_view = ctypes.c_char.from_buffer(probe)
        addr = ctypes.addressof(buf_view)
        ok = _mbind_memory(addr, page_size, numa_node)
        del buf_view
        return ok
    finally:
        probe.close()


def _get_shm_free_bytes(path: str = "/dev/shm") -> int | None:
    try:
        st = os.statvfs(path)
        return int(st.f_bavail) * int(st.f_frsize)
    except OSError:
        return None


def _build_compressed_token_id_map(tokenizer):
    from tokenizers import Regex, normalizers

    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), "\ue000"),
            normalizers.Strip(),
            normalizers.Replace("\ue000", " "),
        ]
    )
    backend_tokenizer = tokenizer.backend_tokenizer
    normalized_text_to_id = {}
    token_id_to_compressed_id = []
    for token_id in range(len(tokenizer)):
        decoded_text = backend_tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in decoded_text:
            # Incomplete byte sequences can decode to the same replacement character.
            normalized_text = backend_tokenizer.id_to_token(token_id)
        else:
            normalized_text = normalizer.normalize_str(decoded_text) or decoded_text
        compressed_id = normalized_text_to_id.setdefault(normalized_text, len(normalized_text_to_id))
        token_id_to_compressed_id.append(compressed_id)
    return token_id_to_compressed_id, len(normalized_text_to_id)


class EngramHasher:
    def __init__(self, config, tokenizer, num_kv_token_slots):
        token_id_to_compressed_id, compressed_vocab_size = _build_compressed_token_id_map(tokenizer)
        expected_compressed_vocab_size = config["engram_compressed_vocab_size"]
        assert compressed_vocab_size == expected_compressed_vocab_size, (
            compressed_vocab_size,
            expected_compressed_vocab_size,
        )
        self.token_id_to_compressed_id = torch.tensor(token_id_to_compressed_id, dtype=torch.int64, device="cuda")
        self.has_vision = config.get("vision_n_layers", 0) > 0
        self.compressed_pad_token_id = token_id_to_compressed_id[config["engram_pad_token_id"]]
        # One compressed token ID per physical KV slot on this rank, including the HOLD page.
        self.compressed_token_ids_by_slot = torch.zeros(num_kv_token_slots, dtype=torch.int64, device="cuda")
        self.max_ngram_size = config["engram_max_ngram_size"]
        self.num_hash_heads = config["engram_n_heads"]
        bucket_counts_by_layer = []
        row_offsets_by_layer = []
        hash_multipliers_by_layer = []
        used_bucket_counts = set()
        min_head_bucket_count = config["engram_vocab_size"]
        multiplier_sample_limit = max(1, (np.iinfo(np.int64).max // compressed_vocab_size) // 2)
        for layer_id in config["engram_layer_ids"]:
            # Reproduce the layer-specific odd multipliers used to address the checkpoint table.
            layer_rng = np.random.default_rng(10007 * layer_id)
            multiplier_samples = layer_rng.integers(
                0, multiplier_sample_limit, size=self.max_ngram_size, dtype=np.int64
            )
            hash_multipliers_by_layer.append(multiplier_samples * 2 + 1)
            layer_bucket_counts = []
            # Every hash head uses a distinct prime as its bucket count.
            for _ in range(self.max_ngram_size - 1):
                candidate_bucket_count = min_head_bucket_count - 1
                for _ in range(self.num_hash_heads):
                    candidate_bucket_count += 1
                    while (
                        candidate_bucket_count in used_bucket_counts
                        or candidate_bucket_count < 2
                        or any(
                            candidate_bucket_count % divisor == 0
                            for divisor in range(2, math.isqrt(candidate_bucket_count) + 1)
                        )
                    ):
                        candidate_bucket_count += 1
                    used_bucket_counts.add(candidate_bucket_count)
                    layer_bucket_counts.append(candidate_bucket_count)
            bucket_counts_by_layer.append(layer_bucket_counts)
            # Each hash head owns a consecutive range of rows in the layer's embedding table.
            row_offsets_by_layer.append(np.cumsum([0, *layer_bucket_counts[:-1]]))
        self.head_bucket_counts = torch.tensor(bucket_counts_by_layer, device="cuda")
        self.head_row_offsets = torch.tensor(np.asarray(row_offsets_by_layer), device="cuda")
        self.hash_multipliers = torch.tensor(np.asarray(hash_multipliers_by_layer), device="cuda")

    def restore_token_history(self, history_rows: list[tuple[int, int, int]], request_to_kv_slots: torch.Tensor):
        history_entries = torch.tensor(history_rows, dtype=torch.int64, device="cpu", pin_memory=True).to(
            self.compressed_token_ids_by_slot.device, non_blocking=True
        )
        num_entries = len(history_rows)
        _restore_cached_token_history_kernel[(triton.cdiv(num_entries, 128),)](
            history_entries,
            request_to_kv_slots,
            self.token_id_to_compressed_id,
            self.compressed_token_ids_by_slot,
            num_entries,
            request_to_kv_slots.stride(0),
            self.token_id_to_compressed_id.numel(),
            self.has_vision,
            128,
        )

    def compute_embedding_row_ids(self, infer_state):
        """Record current tokens and return [tokens, Engram layers, n-gram orders * heads] row IDs."""
        num_tokens = infer_state.input_ids.numel()
        num_layers, num_hash_columns = self.head_bucket_counts.shape
        # Finish the history writes before reading predecessors. A prefill chunk
        # or MTP verification can contain several tokens from one request.
        _store_compressed_token_history_kernel[(triton.cdiv(num_tokens, 256),)](
            infer_state.input_ids,
            infer_state.mem_index,
            self.token_id_to_compressed_id,
            self.compressed_token_ids_by_slot,
            num_tokens,
            self.token_id_to_compressed_id.numel(),
            self.has_vision,
            256,
        )
        embedding_row_ids = torch.empty(
            (num_tokens, num_layers, num_hash_columns), dtype=torch.int64, device=infer_state.input_ids.device
        )
        request_to_kv_slots = infer_state.req_manager.req_to_token_indexs
        _compute_engram_embedding_row_ids_kernel[(triton.cdiv(num_tokens, 16), num_layers)](
            infer_state.position_ids,
            infer_state.dsv4_sparse_req_idx,
            request_to_kv_slots,
            self.compressed_token_ids_by_slot,
            self.hash_multipliers,
            self.head_bucket_counts,
            self.head_row_offsets,
            embedding_row_ids,
            num_tokens,
            request_to_kv_slots.stride(0),
            self.compressed_pad_token_id,
            self.max_ngram_size,
            self.num_hash_heads,
            num_layers,
            16,
            triton.next_power_of_2(self.num_hash_heads),
        )
        return embedding_row_ids


@triton.jit
def _load_compressed_token_ids(
    token_id_to_compressed_id, token_ids, valid_rows, VOCAB_SIZE: tl.constexpr, HAS_VISION: tl.constexpr
):
    # Image cache IDs are outside the text vocabulary and interrupt the n-gram.
    valid_text = valid_rows & (token_ids < VOCAB_SIZE) if HAS_VISION else valid_rows
    return tl.load(token_id_to_compressed_id + token_ids, valid_text, -1)


@triton.jit
def _restore_cached_token_history_kernel(
    history_entries,
    request_to_kv_slots,
    token_id_to_compressed_id,
    compressed_token_ids_by_slot,
    num_entries,
    REQUEST_SLOT_ROW_STRIDE: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    HAS_VISION: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0) * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    valid_row = row < num_entries
    entry = history_entries + row * 3
    request_slot = tl.load(entry, valid_row, 0)
    position = tl.load(entry + 1, valid_row, 0)
    token_id = tl.load(entry + 2, valid_row, 0)
    kv_slot = tl.load(request_to_kv_slots + request_slot * REQUEST_SLOT_ROW_STRIDE + position, valid_row, 0)
    compressed_id = _load_compressed_token_ids(token_id_to_compressed_id, token_id, valid_row, VOCAB_SIZE, HAS_VISION)
    # Requests sharing a cached prefix may restore the same slot and token ID.
    tl.atomic_xchg(compressed_token_ids_by_slot + kv_slot, compressed_id, sem="relaxed", mask=valid_row)


@triton.jit
def _store_compressed_token_history_kernel(
    input_token_ids,
    kv_slots,
    token_id_to_compressed_id,
    compressed_token_ids_by_slot,
    num_tokens,
    VOCAB_SIZE: tl.constexpr,
    HAS_VISION: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
):
    token_row = tl.program_id(0) * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    valid_row = token_row < num_tokens
    token_id = tl.load(input_token_ids + token_row, valid_row, 0)
    kv_slot = tl.load(kv_slots + token_row, valid_row, 0).to(tl.int64)
    compressed_id = _load_compressed_token_ids(token_id_to_compressed_id, token_id, valid_row, VOCAB_SIZE, HAS_VISION)
    tl.store(compressed_token_ids_by_slot + kv_slot, compressed_id, valid_row)


@triton.jit
def _compute_engram_embedding_row_ids_kernel(
    position_ids,
    request_ids,
    request_to_kv_slots,
    compressed_token_ids_by_slot,
    hash_multipliers,
    head_bucket_counts,
    head_row_offsets,
    embedding_row_ids,
    num_tokens,
    REQUEST_SLOT_ROW_STRIDE: tl.constexpr,
    COMPRESSED_PAD_TOKEN_ID: tl.constexpr,
    MAX_NGRAM_SIZE: tl.constexpr,
    NUM_HASH_HEADS: tl.constexpr,
    NUM_HASH_LAYERS: tl.constexpr,
    TOKEN_BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK_SIZE: tl.constexpr,
):
    token_row = tl.program_id(0) * TOKEN_BLOCK_SIZE + tl.arange(0, TOKEN_BLOCK_SIZE)
    layer_index = tl.program_id(1)
    head_index = tl.arange(0, HEAD_BLOCK_SIZE)
    valid_row = token_row < num_tokens
    valid_head = head_index < NUM_HASH_HEADS
    token_position = tl.load(position_ids + token_row, valid_row, 0)
    request_id = tl.load(request_ids + token_row, valid_row, 0).to(tl.int64)
    pad_remaining_history = tl.full((TOKEN_BLOCK_SIZE,), False, tl.int1)
    rolling_hash = tl.full((TOKEN_BLOCK_SIZE,), 0, tl.int64)
    NUM_HASH_COLUMNS: tl.constexpr = (MAX_NGRAM_SIZE - 1) * NUM_HASH_HEADS
    for lookback_distance in tl.static_range(MAX_NGRAM_SIZE):
        history_position = tl.maximum(token_position - lookback_distance, 0)
        history_kv_slot = tl.load(
            request_to_kv_slots + request_id * REQUEST_SLOT_ROW_STRIDE + history_position, valid_row, 0
        ).to(tl.int64)
        history_token_id = tl.load(compressed_token_ids_by_slot + history_kv_slot, valid_row, 0)
        pad_remaining_history |= (token_position < lookback_distance) | (history_token_id == -1)
        compressed_id = tl.where(pad_remaining_history, COMPRESSED_PAD_TOKEN_ID, history_token_id)
        multiplier = tl.load(hash_multipliers + layer_index * MAX_NGRAM_SIZE + lookback_distance)
        rolling_hash = rolling_hash ^ (compressed_id * multiplier)
        if lookback_distance > 0:
            hash_column = (lookback_distance - 1) * NUM_HASH_HEADS + head_index
            head_offset = layer_index * NUM_HASH_COLUMNS + hash_column
            bucket_count = tl.load(head_bucket_counts + head_offset, valid_head, 1)
            row_offset = tl.load(head_row_offsets + head_offset, valid_head, 0)
            row_ids = rolling_hash[:, None] % bucket_count[None, :] + row_offset[None, :]
            tl.store(
                embedding_row_ids + token_row[:, None] * NUM_HASH_LAYERS * NUM_HASH_COLUMNS + head_offset[None, :],
                row_ids,
                valid_row[:, None] & valid_head[None, :],
            )


@triton.jit
def _lookup_fp8_embedding_shard_kernel(
    embedding_row_ids,
    fp8_weights,
    e8m0_scale_exponents,
    output_embeddings,
    total_rows,
    SHARD_ROW_START: tl.constexpr,
    SHARD_ROW_END: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    BLOCK_EMBEDDING: tl.constexpr,
    ROWS_PER_STEP: tl.constexpr = 8,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pids = tl.num_programs(0).to(tl.int64)
    total_rows_i64 = tl.cast(total_rows, tl.int64)
    embedding_column = tl.arange(0, BLOCK_EMBEDDING)[None, :]
    valid_column = embedding_column < EMBEDDING_DIM
    scale_col = embedding_column // 32
    scale_stride: tl.constexpr = EMBEDDING_DIM // 32
    row_offsets = tl.arange(0, ROWS_PER_STEP).to(tl.int64)
    step = num_pids * ROWS_PER_STEP
    for base_row in range(pid * ROWS_PER_STEP, total_rows_i64, step):
        output_row = base_row + row_offsets
        valid_row = output_row < total_rows_i64
        embedding_row_id = tl.load(embedding_row_ids + output_row, valid_row, 0).to(tl.int64)
        row_in_shard = valid_row & (embedding_row_id >= SHARD_ROW_START) & (embedding_row_id < SHARD_ROW_END)
        shard_row = tl.where(row_in_shard, embedding_row_id - SHARD_ROW_START, 0)
        load_mask = row_in_shard[:, None] & valid_column
        fp8_value = tl.load(
            fp8_weights + shard_row[:, None] * EMBEDDING_DIM + embedding_column,
            load_mask,
            0.0,
        ).to(tl.float32)
        # Each E8M0 scale covers 32 consecutive embedding values.
        scale_exponent = tl.load(
            e8m0_scale_exponents + shard_row[:, None] * scale_stride + scale_col,
            load_mask,
            0,
        ).to(tl.uint32)
        scale = (scale_exponent << 23).to(tl.float32, bitcast=True)
        tl.store(
            output_embeddings + output_row[:, None] * EMBEDDING_DIM + embedding_column,
            fp8_value * scale,
            valid_row[:, None] & valid_column,
        )


@triton.jit
def _lookup_fp8_embedding_shard_sorted_kernel(
    sorted_row_ids,
    sorted_dst_indices,
    fp8_weights,
    e8m0_scale_exponents,
    output_embeddings,
    total_rows,
    SHARD_ROW_START: tl.constexpr,
    SHARD_ROW_END: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    BLOCK_EMBEDDING: tl.constexpr,
    ROWS_PER_STEP: tl.constexpr = 8,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pids = tl.num_programs(0).to(tl.int64)
    total_rows_i64 = tl.cast(total_rows, tl.int64)
    embedding_column = tl.arange(0, BLOCK_EMBEDDING)[None, :]
    valid_column = embedding_column < EMBEDDING_DIM
    scale_col = embedding_column // 32
    scale_stride: tl.constexpr = EMBEDDING_DIM // 32
    row_offsets = tl.arange(0, ROWS_PER_STEP).to(tl.int64)
    # Contiguous chunks per CTA walk sorted host rows monotonically for TLB locality.
    rows_per_cta = tl.cdiv(total_rows_i64, num_pids)
    cta_start = pid * rows_per_cta
    cta_end = tl.minimum(cta_start + rows_per_cta, total_rows_i64)
    for base_row in range(cta_start, cta_end, ROWS_PER_STEP):
        idx = base_row + row_offsets
        valid_row = idx < cta_end
        embedding_row_id = tl.load(sorted_row_ids + idx, valid_row, 0).to(tl.int64)
        dst_row = tl.load(sorted_dst_indices + idx, valid_row, 0).to(tl.int64)
        row_in_shard = valid_row & (embedding_row_id >= SHARD_ROW_START) & (embedding_row_id < SHARD_ROW_END)
        shard_row = tl.where(row_in_shard, embedding_row_id - SHARD_ROW_START, 0)
        load_mask = row_in_shard[:, None] & valid_column
        fp8_value = tl.load(
            fp8_weights + shard_row[:, None] * EMBEDDING_DIM + embedding_column,
            load_mask,
            0.0,
        ).to(tl.float32)
        scale_exponent = tl.load(
            e8m0_scale_exponents + shard_row[:, None] * scale_stride + scale_col,
            load_mask,
            0,
        ).to(tl.uint32)
        scale = (scale_exponent << 23).to(tl.float32, bitcast=True)
        tl.store(
            output_embeddings + dst_row[:, None] * EMBEDDING_DIM + embedding_column,
            fp8_value * scale,
            valid_row[:, None] & valid_column,
        )


class EngramEmbeddingWeight(BaseWeightTpl):
    """One row-sharded FP8 table in pinned host memory; the GPU reads it through UVA."""

    def __init__(
        self,
        weight_prefix,
        num_embeddings,
        embedding_dim,
        tp_rank: int | None = None,
        tp_world_size: int | None = None,
        force_shared_shm: bool = False,
    ):
        super().__init__()
        if tp_rank is not None:
            self.tp_rank_ = tp_rank
        if tp_world_size is not None:
            self.tp_world_size_ = tp_world_size
        self._force_shared_shm = bool(force_shared_shm)
        self.weight_prefix = weight_prefix
        self.embedding_dim = embedding_dim
        self._shard_row_capacity = (num_embeddings + self.tp_world_size_ - 1) // self.tp_world_size_
        self._shard_row_start = self.tp_rank_ * self._shard_row_capacity
        self._shard_row_end = min(num_embeddings, self._shard_row_start + self._shard_row_capacity)
        self._numa_node: int | None = None
        self._create_weight()

    def _resolve_dp_shm_target(self, table_bytes: int) -> tuple[str, int | None]:
        base_name = f"{self.weight_prefix}_tp{self.tp_rank_}"
        if not _is_engram_numa_local_shm_enabled():
            return base_name, None
        numa_node = _detect_local_gpu_numa_node()
        if numa_node is None:
            logger.info("Engram NUMA-local shm skipped for %s (single NUMA socket)", base_name)
            return base_name, None
        numa_name = f"{base_name}_numa{numa_node}"
        phys_base = get_service_shm_name(base_name)
        phys_numa = get_service_shm_name(numa_name)
        min_free_bytes = _get_engram_numa_min_free_bytes()
        existing_numa = os.path.exists(f"/dev/shm/{phys_numa}")
        existing_base = os.path.exists(f"/dev/shm/{phys_base}")
        if existing_base and not existing_numa:
            logger.info("Engram NUMA-local shm falling back to existing shared %s", base_name)
            return base_name, None
        if not existing_numa:
            # Account for total new replica bytes (up to 2 replicas across the 2 sockets) in addition
            # to the configured /dev/shm free-space floor.
            online_nodes = _get_online_numa_nodes()
            existing_socket_replicas = sum(
                1
                for n in (online_nodes if len(online_nodes) == 2 else (numa_node,))
                if os.path.exists(f"/dev/shm/{get_service_shm_name(f'{base_name}_numa{n}')}")
            )
            remaining_replicas = max(1, (2 if len(online_nodes) == 2 else 1) - existing_socket_replicas)
            required_bytes = max(min_free_bytes, remaining_replicas * (table_bytes + 2))
            free_bytes = _get_shm_free_bytes("/dev/shm")
            if free_bytes is None or free_bytes < required_bytes:
                logger.warning(
                    "Engram NUMA-local shm skipped for %s: /dev/shm free %.1f GiB < %.1f GiB required",
                    base_name,
                    (free_bytes or 0) / (1024 ** 3),
                    required_bytes / (1024 ** 3),
                )
                return base_name, None
        if not _probe_mbind_supported(numa_node):
            logger.warning(
                "Engram NUMA-local shm skipped for %s: mbind(MPOL_BIND, node=%d) unavailable",
                base_name,
                numa_node,
            )
            return base_name, None
        return numa_name, numa_node

    def _create_weight(self):
        weight_bytes = self._shard_row_capacity * self.embedding_dim
        scale_bytes = self._shard_row_capacity * (self.embedding_dim // 32)
        logger.info(
            f"Allocating {self.weight_prefix}: TP rank {self.tp_rank_}, "
            f"pinned table {(weight_bytes + scale_bytes) / 2**30:.2f} GiB"
        )
        table_bytes = weight_bytes + scale_bytes
        self._host_shm = None
        self._numa_node = None
        if get_dp_size() > 1 or self._force_shared_shm:
            # Hold a node-wide allocation lock across decision, shm creation, and mbind so concurrent
            # ranks never race on /dev/shm free space or create an extra fallback replica.
            base_name = f"{self.weight_prefix}_tp{self.tp_rank_}"
            phys_base = get_service_shm_name(base_name)
            with FileLock(f"/tmp/{phys_base}.numa.alloc.lock"):
                shm_name, bind_numa_node = self._resolve_dp_shm_target(table_bytes)
                phys_target = get_service_shm_name(shm_name)
                target_exists = os.path.exists(f"/dev/shm/{phys_target}")
                if not target_exists:
                    free_bytes = _get_shm_free_bytes("/dev/shm")
                    if free_bytes is not None and free_bytes < table_bytes + 2:
                        import errno

                        raise OSError(
                            errno.ENOSPC,
                            f"Insufficient /dev/shm free space for Engram {shm_name}: "
                            f"free {free_bytes / 2**30:.2f} GiB < required {(table_bytes + 2) / 2**30:.2f} GiB",
                        )
                created_new_numa = bind_numa_node is not None and not target_exists
                self._host_shm = create_or_link_shm(shm_name, table_bytes + 2)
                self._host_mapping = self._host_shm._mmap
                if bind_numa_node is not None:
                    # Bind virtual address range to the local NUMA socket BEFORE first-touch writes.
                    buf_view = ctypes.c_char.from_buffer(self._host_mapping)
                    addr = ctypes.addressof(buf_view)
                    bound = _mbind_memory(addr, table_bytes + 2, bind_numa_node)
                    del buf_view
                    if bound:
                        self._numa_node = bind_numa_node
                        logger.info(
                            "Bound Engram shm %s (%.2f GiB) to NUMA node %d",
                            shm_name,
                            table_bytes / 2**30,
                            bind_numa_node,
                        )
                    elif created_new_numa:
                        # Unlink the newly created unbound NUMA shm and fall back to base shared table.
                        logger.warning(
                            "mbind failed on newly created %s; unlinking and falling back to %s",
                            shm_name,
                            base_name,
                        )
                        try:
                            self._host_shm.close()
                        finally:
                            try:
                                self._host_shm.unlink()
                            except FileNotFoundError:
                                pass
                        self._host_shm = create_or_link_shm(base_name, table_bytes + 2)
                        self._host_mapping = self._host_shm._mmap
            self._loaded_components = np.ndarray((2,), dtype=np.uint8, buffer=self._host_mapping, offset=table_bytes)
            self._load_lock = FileLock(f"/tmp/{self._host_shm.name}.load.lock")
        else:
            self._host_mapping = mmap.mmap(-1, table_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            self._loaded_components = [False, False]
            self._load_lock = nullcontext()
        self._host_mapping.madvise(mmap.MADV_HUGEPAGE)
        host_storage = torch.frombuffer(self._host_mapping, dtype=torch.uint8, count=table_bytes)
        if self._host_shm is not None:
            # SharedMemory closes the mapping when its owner is released.
            host_storage.untyped_storage()._shared_memory_owner = self._host_shm
        self._host_fp8_weights = (
            host_storage[:weight_bytes].view(torch.float8_e4m3fn).view(self._shard_row_capacity, self.embedding_dim)
        )
        self._host_e8m0_scales = (
            host_storage[weight_bytes:]
            .view(torch.float8_e8m0fnu)
            .view(self._shard_row_capacity, self.embedding_dim // 32)
        )

    def load_hf_weights(self, weights):
        shard_components = (("weight", self._host_fp8_weights), ("scale", self._host_e8m0_scales))
        for component_index, (suffix, host_tensor) in enumerate(shard_components):
            checkpoint_name = f"{self.weight_prefix}.{suffix}"
            if checkpoint_name in weights:
                with self._load_lock:
                    if not self._loaded_components[component_index]:
                        host_tensor[: self._shard_row_end - self._shard_row_start].copy_(
                            weights[checkpoint_name][self._shard_row_start : self._shard_row_end]
                        )
                        self._loaded_components[component_index] = True

    def verify_load(self):
        if not all(self._loaded_components):
            return False
        # Weight and scale are views of one contiguous host storage.
        register_cpu_tensor_storage(self._host_fp8_weights)
        return True

    def gather_local(self, embedding_row_ids, *, sort_rows: bool = False):
        """Gather this TP shard's contributions as [tokens, n-gram heads, embedding dim]."""
        embedding_row_ids = embedding_row_ids.contiguous()
        embeddings = torch.empty(
            (*embedding_row_ids.shape, self.embedding_dim), dtype=torch.bfloat16, device=embedding_row_ids.device
        )
        total_rows = embedding_row_ids.numel()
        if total_rows == 0:
            return embeddings
        max_ctas = get_engram_gather_max_ctas()
        rows_per_step = ENGRAM_GATHER_ROWS_PER_STEP
        num_steps = triton.cdiv(total_rows, rows_per_step)
        grid_ctas = min(num_steps, max_ctas) if max_ctas > 0 else num_steps
        use_sorted = (
            sort_rows
            and self.tp_world_size_ == 1
            and total_rows >= ENGRAM_GATHER_SORT_MIN_ROWS
            and _is_engram_gather_sort_enabled()
            and not (embedding_row_ids.is_cuda and torch.cuda.is_current_stream_capturing())
        )
        if use_sorted:
            sorted_ids, sorted_dst_indices = torch.sort(embedding_row_ids.reshape(-1))
            _lookup_fp8_embedding_shard_sorted_kernel[(grid_ctas,)](
                sorted_ids,
                sorted_dst_indices,
                self._host_fp8_weights,
                self._host_e8m0_scales.view(torch.uint8),
                embeddings,
                total_rows,
                self._shard_row_start,
                self._shard_row_end,
                self.embedding_dim,
                triton.next_power_of_2(self.embedding_dim),
                rows_per_step,
                num_warps=8,
            )
        else:
            _lookup_fp8_embedding_shard_kernel[(grid_ctas,)](
                embedding_row_ids,
                self._host_fp8_weights,
                self._host_e8m0_scales.view(torch.uint8),
                embeddings,
                total_rows,
                self._shard_row_start,
                self._shard_row_end,
                self.embedding_dim,
                triton.next_power_of_2(self.embedding_dim),
                rows_per_step,
                num_warps=8,
            )
        return embeddings

    def reduce_embeddings(self, embeddings, tp_group):
        if self.tp_world_size_ > 1:
            # Preserve the original 3D input for all-reduce backend selection.
            all_reduce(embeddings, group=tp_group)
        return embeddings.flatten(1)

    def lookup_rows(self, embedding_row_ids, tp_group, *, sort_rows: bool = False):
        return self.reduce_embeddings(self.gather_local(embedding_row_ids, sort_rows=sort_rows), tp_group)


@triton.jit
def _add_gated_engram_value_kernel(
    residual_streams,
    projected_key_value,
    query_norm_weights,
    key_norm_weights,
    text_token_mask,
    output_streams,
    RESIDUAL_TOKEN_STRIDE: tl.constexpr,
    KEY_VALUE_TOKEN_STRIDE: tl.constexpr,
    OUTPUT_TOKEN_STRIDE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    RMS_NORM_EPS: tl.constexpr,
    HAS_TEXT_TOKEN_MASK: tl.constexpr,
    BLOCK_HIDDEN: tl.constexpr,
):
    token_row = tl.program_id(0).to(tl.int64)
    stream_id = tl.program_id(1)
    hidden_column = tl.arange(0, BLOCK_HIDDEN)
    valid_column = hidden_column < HIDDEN_SIZE
    stream_column = stream_id * HIDDEN_SIZE + hidden_column
    residual = tl.load(residual_streams + token_row * RESIDUAL_TOKEN_STRIDE + stream_column, valid_column, 0).to(
        tl.float32
    )
    memory_key = tl.load(projected_key_value + token_row * KEY_VALUE_TOKEN_STRIDE + stream_column, valid_column, 0).to(
        tl.float32
    )
    query_norm_weight = tl.load(query_norm_weights + stream_column, valid_column, 0).to(tl.float32)
    key_norm_weight = tl.load(key_norm_weights + stream_column, valid_column, 0).to(tl.float32)
    weighted_dot = tl.sum(residual * memory_key * query_norm_weight * key_norm_weight, 0)
    query_inv_rms = tl.rsqrt(tl.sum(residual * residual, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
    key_inv_rms = tl.rsqrt(tl.sum(memory_key * memory_key, 0) / HIDDEN_SIZE + RMS_NORM_EPS)
    weighted_dot *= query_inv_rms * key_inv_rms * HIDDEN_SIZE ** -0.5
    gate_weight = tl.sigmoid(libdevice.copysign(tl.sqrt(tl.maximum(tl.abs(weighted_dot), 1e-6)), weighted_dot))
    if HAS_TEXT_TOKEN_MASK:
        gate_weight = tl.where(tl.load(text_token_mask + token_row), gate_weight, 0.0)
    # The value is shared by all streams and follows their keys in the projection.
    shared_memory_value = tl.load(
        projected_key_value + token_row * KEY_VALUE_TOKEN_STRIDE + NUM_STREAMS * HIDDEN_SIZE + hidden_column,
        valid_column,
        0,
    ).to(tl.float32)
    tl.store(
        output_streams + token_row * OUTPUT_TOKEN_STRIDE + stream_column,
        residual + gate_weight * shared_memory_value,
        valid_column,
    )


def apply_engram_to_streams(
    residual_streams,
    embedding_row_ids,
    layer_weight,
    rms_norm_eps,
    tp_group,
    text_token_mask=None,
    local_embedding=None,
    sort_rows: bool = False,
):
    """Look up n-gram embeddings and add a gated memory value to each residual stream."""
    embeddings = (
        (
            layer_weight.engram_embed_.lookup_rows(embedding_row_ids, tp_group, sort_rows=True)
            if sort_rows
            else layer_weight.engram_embed_.lookup_rows(embedding_row_ids, tp_group)
        )
        if local_embedding is None
        else layer_weight.engram_embed_.reduce_embeddings(local_embedding, tp_group)
    )
    projected_key_value = layer_weight.engram_wkv_.mm(embeddings)
    num_streams, hidden_size = residual_streams.shape[-2:]
    output_streams = torch.empty(residual_streams.shape, dtype=residual_streams.dtype, device=residual_streams.device)
    _add_gated_engram_value_kernel[(residual_streams.shape[0], num_streams)](
        residual_streams,
        projected_key_value,
        layer_weight.engram_q_.weight,
        layer_weight.engram_k_.weight,
        text_token_mask,
        output_streams,
        residual_streams.stride(0),
        projected_key_value.stride(0),
        output_streams.stride(0),
        num_streams,
        hidden_size,
        rms_norm_eps,
        text_token_mask is not None,
        triton.next_power_of_2(hidden_size),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output_streams
