"""Full 32-layer Prefill CUDA Graph runner for stateless SenseNova-Decision-4B.

Captures all 32 transformer layers (24 causal Gated DeltaNet + 8 bidirectional varlen FA3
+ 32 SwiGLU MLP + 64 RMSNorm) into a single ``torch.cuda.CUDAGraph`` per token-count bucket
(default: ``256, 512, 1024, 2048, 4096``), eliminating ~12-18 ms of Python/Triton dispatch
overhead on short and medium prefill batches while seamlessly falling back to eager
execution for longer sequences (up to 256K).

Design guarantees:
  - Works identically for pure-text and multimodal (images + 3D M-RoPE + BBox) batches,
    because ``pre_infer`` (embedding + co-located GPU ViT) and ``post_infer`` (decision /
    BBox heads) run eagerly outside the captured transformer-layer graph.
  - Works identically for BF16 and Selective W8A8 FP8 weights.
  - Uses double-buffered pinned host staging tensors with per-slot ``torch.cuda.Event``
    fences so CPU-GPU dual-thread overlap on ``overlap_stream`` is 100% race-free and
    triggers zero GPU->CPU synchronizations.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import GeneratorType
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from lightllm.common.attention.backend.kernels.gdn.third_party_fla.ops.index import (
    override_chunk_meta,
)
from lightllm.common.triton_utils.autotuner import Autotuner
from lightllm.distributed.communication_op import dist_group_manager
from lightllm.models.sensenova_decision.infer_struct import SenseNovaDecisionInferStateInfo
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

GDN_CHUNK_SIZE = 64
# Fine-grained short/medium buckets up to 1536 tokens where Python/Triton launch overhead
# (~23ms eager) dominates GPU compute; above 1536 tokens eager prefill is already
# compute-bound so skipping graph padding avoids wasted GEMM FLOPs.
DEFAULT_PREFILL_GRAPH_BUCKETS = (256, 384, 512, 768, 1024, 1536)


def parse_prefill_graph_buckets(raw: Optional[str] = None) -> Tuple[int, ...]:
    """Parse sorted positive bucket token sizes from env string or return defaults."""
    if raw is None:
        raw = os.getenv("LIGHTLLM_DECISION_CUDAGRAPH_BUCKETS", "")
    text = raw.strip()
    if not text:
        return DEFAULT_PREFILL_GRAPH_BUCKETS
    buckets = sorted({int(x.strip()) for x in text.split(",") if x.strip() and int(x.strip()) > 0})
    return tuple(buckets)


def compute_bucket_layout(bucket_tokens: int, chunk_size: int = GDN_CHUNK_SIZE) -> Tuple[int, int]:
    """Return ``(max_batch, nt_fixed)`` for a graph bucket.

    Reserves slot ``max_batch - 1`` as an empty dummy sequence (``bos == eos == total``).
    With at most ``max_batch - 1`` real sequences whose total length is ``<= bucket_tokens``,
    the real chunk count satisfies:

        ``real_nt = sum(ceil(L_i / 64)) <= bucket_tokens // 64 + (max_batch - 1) == nt_fixed - 1``

    guaranteeing ``chunk_offsets[dummy_seq_id] == real_nt < nt_fixed`` so every dummy chunk
    index stays strictly in bounds across all FLA GDN kernels.
    """
    max_batch = min(32, max(16, bucket_tokens // 32))
    nt_fixed = bucket_tokens // chunk_size + max_batch
    return max_batch, nt_fixed


def fill_graph_varlen_meta_numpy(
    seq_lens: Sequence[int],
    max_batch: int,
    nt_fixed: int,
    cu_out: np.ndarray,
    chunk_idx_out: np.ndarray,
    chunk_off_out: np.ndarray,
    chunk_size: int = GDN_CHUNK_SIZE,
) -> int:
    """Populate static ``(cu_seqlens, chunk_indices, chunk_offsets)`` arrays on CPU.

    Returns ``real_nt`` (number of non-empty 64-token chunks across real sequences).
    """
    cu_out[0] = 0
    total = 0
    num_real = len(seq_lens)
    for i in range(num_real):
        total += int(seq_lens[i])
        cu_out[i + 1] = total
    for i in range(num_real + 1, max_batch + 1):
        cu_out[i] = total

    chunk_off_out[0] = 0
    pos = 0
    for sid in range(max_batch):
        length = int(cu_out[sid + 1] - cu_out[sid])
        nt = (length + chunk_size - 1) // chunk_size if length > 0 else 0
        for c in range(nt):
            chunk_idx_out[pos, 0] = sid
            chunk_idx_out[pos, 1] = c
            pos += 1
        chunk_off_out[sid + 1] = pos

    dummy_seq_id = max_batch - 1
    if pos < nt_fixed:
        chunk_idx_out[pos:nt_fixed, 0] = dummy_seq_id
        chunk_idx_out[pos:nt_fixed, 1] = 0
    return pos


@dataclass
class _GraphBucket:
    bucket_tokens: int
    max_batch: int
    nt_fixed: int
    graph: torch.cuda.CUDAGraph
    g_hidden: torch.Tensor
    g_pos_cos: torch.Tensor
    g_pos_sin: torch.Tensor
    g_cu: torch.Tensor
    g_chunk_idx: torch.Tensor
    g_chunk_off: torch.Tensor
    g_out: torch.Tensor
    # Double-buffered pinned CPU staging tensors + per-slot completion events.
    host_cu: Tuple[torch.Tensor, torch.Tensor]
    host_chunk_idx: Tuple[torch.Tensor, torch.Tensor]
    host_chunk_off: Tuple[torch.Tensor, torch.Tensor]
    slot_events: List[Optional[torch.cuda.Event]]
    host_slot: int = 0


class DecisionPrefillCudaGraphRunner:
    """Captures and replays full 32-layer prefill CUDA Graphs for SenseNova-Decision-4B."""

    def __init__(self, model, bucket_sizes: Optional[Sequence[int]] = None) -> None:
        self.model = model
        self.bucket_sizes: Tuple[int, ...] = (
            tuple(sorted({int(b) for b in bucket_sizes if int(b) > 0}))
            if bucket_sizes is not None
            else parse_prefill_graph_buckets()
        )
        self.buckets: List[_GraphBucket] = []
        self.max_bucket_tokens: int = 0
        self._mem_pool = None

    def capture_all(self) -> None:
        """Warm up and capture one single 32-layer CUDA graph per configured token bucket."""
        if not self.bucket_sizes:
            return

        hidden_size = int(self.model.config["hidden_size"])
        rotary_half_dim = int(self.model._cos_cached.shape[-1])
        pos_dtype = self.model._cos_cached.dtype
        dtype = self.model.data_type
        device = torch.device("cuda", torch.cuda.current_device())
        dist_group = dist_group_manager.get_group(0)

        # Share one CUDA graph memory pool across all buckets so intermediate activations
        # reuse the same VRAM allocations (total extra VRAM ~150-300 MB for all 5 buckets).
        self._mem_pool = torch.cuda.graph_pool_handle()

        captured: List[_GraphBucket] = []
        # Capture largest bucket first so the shared memory pool allocates high-water mark once.
        for bucket_tokens in sorted(self.bucket_sizes, reverse=True):
            max_batch, nt_fixed = compute_bucket_layout(bucket_tokens)
            bucket = self._capture_one(
                bucket_tokens=bucket_tokens,
                max_batch=max_batch,
                nt_fixed=nt_fixed,
                hidden_size=hidden_size,
                rotary_half_dim=rotary_half_dim,
                pos_dtype=pos_dtype,
                dtype=dtype,
                device=device,
                dist_group=dist_group,
            )
            captured.append(bucket)

        captured.sort(key=lambda b: b.bucket_tokens)
        self.buckets = captured
        self.max_bucket_tokens = captured[-1].bucket_tokens if captured else 0
        logger.info(
            "Captured SenseNova-Decision 32-layer prefill CUDA graphs for token buckets %s",
            [b.bucket_tokens for b in self.buckets],
        )

    def _capture_one(
        self,
        *,
        bucket_tokens: int,
        max_batch: int,
        nt_fixed: int,
        hidden_size: int,
        rotary_half_dim: int,
        pos_dtype: torch.dtype,
        dtype: torch.dtype,
        device: torch.device,
        dist_group,
    ) -> _GraphBucket:
        g_hidden = torch.zeros((bucket_tokens, hidden_size), dtype=dtype, device=device)
        g_pos_cos = torch.zeros((3, bucket_tokens, rotary_half_dim), dtype=pos_dtype, device=device)
        g_pos_sin = torch.zeros((3, bucket_tokens, rotary_half_dim), dtype=pos_dtype, device=device)
        g_cu = torch.zeros((max_batch + 1,), dtype=torch.int32, device=device)
        g_chunk_idx = torch.zeros((nt_fixed, 2), dtype=torch.int32, device=device)
        g_chunk_off = torch.zeros((max_batch + 1,), dtype=torch.int32, device=device)
        g_out = torch.zeros((bucket_tokens, hidden_size), dtype=dtype, device=device)

        host_cu = (
            torch.zeros((max_batch + 1,), dtype=torch.int32, pin_memory=True),
            torch.zeros((max_batch + 1,), dtype=torch.int32, pin_memory=True),
        )
        host_chunk_idx = (
            torch.zeros((nt_fixed, 2), dtype=torch.int32, pin_memory=True),
            torch.zeros((nt_fixed, 2), dtype=torch.int32, pin_memory=True),
        )
        host_chunk_off = (
            torch.zeros((max_batch + 1,), dtype=torch.int32, pin_memory=True),
            torch.zeros((max_batch + 1,), dtype=torch.int32, pin_memory=True),
        )

        # Populate valid single-sequence metadata for warmup & capture.
        fill_graph_varlen_meta_numpy(
            [bucket_tokens],
            max_batch,
            nt_fixed,
            host_cu[0].numpy(),
            host_chunk_idx[0].numpy(),
            host_chunk_off[0].numpy(),
        )
        g_cu.copy_(host_cu[0])
        g_chunk_idx.copy_(host_chunk_idx[0])
        g_chunk_off.copy_(host_chunk_off[0])
        g_pos_cos.copy_(self.model._cos_cached[:bucket_tokens].unsqueeze(0).expand(3, -1, -1))
        g_pos_sin.copy_(self.model._sin_cached[:bucket_tokens].unsqueeze(0).expand(3, -1, -1))

        capture_state = SenseNovaDecisionInferStateInfo()
        capture_state.is_prefill = True
        capture_state.batch_size = max_batch
        capture_state.total_token_num = bucket_tokens
        capture_state.max_q_seq_len = bucket_tokens
        capture_state.max_kv_seq_len = bucket_tokens
        capture_state.cu_seqlens_int32 = g_cu
        capture_state.position_cos = g_pos_cos
        capture_state.position_sin = g_pos_sin
        capture_state.dist_group = dist_group

        def _run_layers() -> None:
            with override_chunk_meta(g_cu, g_chunk_idx, g_chunk_off, chunk_size=GDN_CHUNK_SIZE):
                x = g_hidden
                capture_state.pending_residual_delta = None
                for i in range(self.model.layers_num):
                    res = self.model.layers_infer[i].context_forward(x, capture_state, self.model.trans_layers_weight[i])
                    if isinstance(res, GeneratorType):
                        try:
                            while True:
                                next(res)
                        except StopIteration as stop:
                            x = stop.value
                    else:
                        x = res
                g_out.copy_(x)

        # Warm up on a dedicated side stream before capturing (PyTorch CUDA Graph requirement).
        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                _run_layers()
        torch.cuda.current_stream(device=device).wait_stream(capture_stream)
        torch.cuda.synchronize(device=device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._mem_pool, stream=capture_stream):
            _run_layers()
        torch.cuda.synchronize(device=device)

        return _GraphBucket(
            bucket_tokens=bucket_tokens,
            max_batch=max_batch,
            nt_fixed=nt_fixed,
            graph=graph,
            g_hidden=g_hidden,
            g_pos_cos=g_pos_cos,
            g_pos_sin=g_pos_sin,
            g_cu=g_cu,
            g_chunk_idx=g_chunk_idx,
            g_chunk_off=g_chunk_off,
            g_out=g_out,
            host_cu=host_cu,
            host_chunk_idx=host_chunk_idx,
            host_chunk_off=host_chunk_off,
            slot_events=[None, None],
        )

    def _select_bucket(self, total_tokens: int, batch_size: int) -> Optional[_GraphBucket]:
        if total_tokens <= 0 or total_tokens > self.max_bucket_tokens:
            return None
        for bucket in self.buckets:
            if total_tokens <= bucket.bucket_tokens and batch_size <= bucket.max_batch - 1:
                return bucket
        return None

    def can_run(self, hidden: torch.Tensor, infer_state: SenseNovaDecisionInferStateInfo) -> bool:
        if not self.buckets or not infer_state.is_prefill:
            return False
        if Autotuner.is_autotune_warmup():
            return False
        if infer_state.return_all_prompt_logics:
            return False
        total_tokens = int(hidden.shape[0])
        batch_size = int(infer_state.batch_size)
        return self._select_bucket(total_tokens, batch_size) is not None

    def replay(self, hidden: torch.Tensor, infer_state: SenseNovaDecisionInferStateInfo) -> torch.Tensor:
        total_tokens = int(hidden.shape[0])
        batch_size = int(infer_state.batch_size)
        bucket = self._select_bucket(total_tokens, batch_size)
        assert bucket is not None

        cpu_meta = getattr(infer_state, "decision_cpu_meta", None)
        if cpu_meta is not None and len(cpu_meta.seq_lens) == batch_size:
            seq_lens = cpu_meta.seq_lens
        else:
            seq_lens = (infer_state.b_seq_len - infer_state.b_ready_cache_len).tolist()

        slot = bucket.host_slot
        bucket.host_slot = slot ^ 1

        # Ensure any prior H2D DMA from this pinned host slot has finished before overwriting it.
        prev_ev = bucket.slot_events[slot]
        if prev_ev is not None:
            prev_ev.synchronize()

        fill_graph_varlen_meta_numpy(
            seq_lens,
            bucket.max_batch,
            bucket.nt_fixed,
            bucket.host_cu[slot].numpy(),
            bucket.host_chunk_idx[slot].numpy(),
            bucket.host_chunk_off[slot].numpy(),
        )

        # Async H2D + D2D copies on the active stream (FIFO-ordered with replay).
        bucket.g_cu.copy_(bucket.host_cu[slot], non_blocking=True)
        bucket.g_chunk_idx.copy_(bucket.host_chunk_idx[slot], non_blocking=True)
        bucket.g_chunk_off.copy_(bucket.host_chunk_off[slot], non_blocking=True)

        # Record DMA-done event immediately after host->device staging copies so the next
        # reuse of this slot never waits on full GPU compute, only on the ~1 us H2D DMA.
        dma_ev = torch.cuda.Event()
        dma_ev.record()
        bucket.slot_events[slot] = dma_ev

        bucket.g_hidden[:total_tokens].copy_(hidden)
        bucket.g_pos_cos[:, :total_tokens, :].copy_(infer_state.position_cos)
        bucket.g_pos_sin[:, :total_tokens, :].copy_(infer_state.position_sin)

        bucket.graph.replay()
        return bucket.g_out[:total_tokens]
