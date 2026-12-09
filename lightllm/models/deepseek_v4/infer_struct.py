import dataclasses
import functools
from typing import Literal

import torch
from lightllm.common.basemodel import InferStateInfo
from lightllm.common.attention_state.bounded_att import FP8E8M0SlidingWindowState, WindowCompressorState
from lightllm.common.attention_state.full_att.compressed_att.compressed_att_state import (
    CompressedAttentionState,
    CompressedAttentionLayerView,
)
from .triton_kernel.norm_rope import gather_rope_tables
from lightllm.models.deepseek_v4.swa_prefill_workspace import prepare_swa_prefill_workspace

C4_PREFILL_LOGITS_BUDGET_BYTES = 512 * 1024 * 1024


@dataclasses.dataclass
class C4IndexerMetadata:
    """Shared paged scorer inputs for the C4 layers of one forward."""

    row_page_table: torch.Tensor
    valid_lengths: torch.Tensor
    context_lengths: torch.Tensor
    rows_per_chunk: int
    schedulers: tuple[torch.Tensor, ...]


class DeepseekV4InferStateInfo(InferStateInfo):
    """Per-forward inputs, derived indices and attention metadata.

    Indices and metadata are built for this batch and reused by its layers.
    SWA and compressor rings are owned by the model's bounded State.
    """

    @property
    def swa_state(self) -> FP8E8M0SlidingWindowState:
        return self.att_state_manager.get_state(
            model_role=self.att_state_role,
            state_type_filter="swa_",
            logical_layer_id=self.first_logical_layer_id,
            state_class=FP8E8M0SlidingWindowState,
        )

    def get_compressor_state(
        self, logical_layer_id: int, target: Literal["kv", "indexer"] = "kv"
    ) -> WindowCompressorState:
        """按当前层和用途选择独立的窗口压缩器。"""
        return self.att_state_manager.get_state(
            model_role=self.att_state_role,
            state_type_filter=f"compressor_{target}_",
            logical_layer_id=logical_layer_id,
            state_class=WindowCompressorState,
        )

    def get_compressed_kv_state(self, logical_layer_id: int) -> CompressedAttentionState:
        return self.att_state_manager.get_state(
            model_role=self.att_state_role,
            state_type_filter="compressed",
            logical_layer_id=logical_layer_id,
            state_class=CompressedAttentionState,
        )

    def get_compressed_kv_view(self, logical_layer_id: int) -> CompressedAttentionLayerView:
        return self.get_compressed_kv_state(logical_layer_id).get_layer_view(logical_layer_id)

    def get_att_kv(self, logical_layer_id: int):
        """Return the layer's packed SWA rows (the prefill workspace during prefill) and its packed
        compressed KV, or None for a layer without compression."""
        state = self.swa_state
        config = state.config
        row_bytes = config.get_packed_kv_bytes(config.page_token_size)
        if self.is_prefill:
            swa = self.swa_prefill_workspace.swa_buffer[config.logical_layer_ids.index(logical_layer_id)]
        else:
            swa = state.get_layer_view(logical_layer_id=logical_layer_id)
        compressed_kv = None
        if self.dsv4_layer_compress_ratios[logical_layer_id]:
            compressed_kv = self.get_compressed_kv_view(logical_layer_id=logical_layer_id).kv
        return swa.view(-1, row_bytes), compressed_kv

    def __init__(self):
        super().__init__()
        self.position_cos_sliding = None
        self.position_sin_sliding = None
        self.position_cos_compress = None
        self.position_sin_compress = None
        # Layer-independent indices are built once per forward in init_some_extra_state.
        self.dsv4_sparse_req_idx = None
        self.dsv4_swa_indices = None
        self.dsv4_swa_lengths = None
        self.dsv4_swa_write_slots = None
        self.dsv4_swa_runtime_write_slots = None
        self.dsv4_image_left = None
        self.dsv4_image_right = None
        self.dsv4_c128_indices = None
        self.dsv4_c128_lengths = None
        self.dsv4_c4_indices = None
        self.dsv4_c4_lengths = None
        self.dsv4_workspace = None
        self.dsv4_layer_compress_ratios: dict[int, int] = {}
        # Prefill only: the step's sliding-window cache staging, see swa_prefill_workspace.py.
        self.swa_prefill_workspace = None
        # token -> batch-position map for the compressor; built per prefill forward in init_some_extra_state.
        self._dsv4_token_to_batch_idx = None
        # The first C4 layer builds metadata and later layers reuse it within this forward.
        # During CUDA Graph capture its tensor producers become graph nodes. Replay updates
        # those captured buffers from staged inputs; copy_for_cuda_graph skips this container.
        self.c4_indexer_metadata: C4IndexerMetadata | None = None

    def init_some_extra_state(self, model):
        self.first_logical_layer_id = model.layers_infer[0].layer_num_
        self.first_c4_logical_layer_id = None
        has_c128_layer = False
        ratios = model.config["compress_ratios"]
        self.dsv4_layer_compress_ratios = {}
        for layer in model.layers_infer:
            compress_ratio = ratios[layer.layer_num_] if layer.layer_num_ < len(ratios) else 0
            self.dsv4_layer_compress_ratios[layer.layer_num_] = compress_ratio
            if compress_ratio == 4 and self.first_c4_logical_layer_id is None:
                self.first_c4_logical_layer_id = layer.layer_num_
            if compress_ratio == 128:
                has_c128_layer = True
        self.c4_indexer_metadata = None  # Rebuild for each eager forward or graph capture.
        self.dsv4_c4_indices = None
        self.dsv4_c4_lengths = None
        self.dsv4_c128_indices = None
        self.dsv4_c128_lengths = None
        super().init_some_extra_state(model)  # sets position_ids, b_q_seq_len, b_q_start_loc (prefill)
        self.swa_prefill_workspace = prepare_swa_prefill_workspace(self, model) if self.is_prefill else None
        pos = self.position_ids
        (
            self.position_cos_sliding,
            self.position_sin_sliding,
            self.position_cos_compress,
            self.position_sin_compress,
        ) = gather_rope_tables(
            pos,
            (
                model._cos_cached_sliding,
                model._sin_cached_sliding,
                model._cos_cached_compress,
                model._sin_cached_compress,
            ),
        )
        # Per-token request id (decode: one token per req; prefill: ragged -> repeat by q-len).
        # Layer-independent; the swa kernel + build_metadata's c4/c128 readers all reuse it.
        if self.is_prefill:
            self.dsv4_sparse_req_idx = torch.repeat_interleave(
                self.b_req_idx, self.b_q_seq_len, output_size=pos.numel()
            )
            self._dsv4_token_to_batch_idx = torch.repeat_interleave(
                torch.arange(self.b_req_idx.shape[0], dtype=torch.int32, device=self.b_req_idx.device),
                self.b_q_seq_len,
                output_size=pos.numel(),
            )
        else:
            self.dsv4_sparse_req_idx = self.b_req_idx
            self._dsv4_token_to_batch_idx = None
        self.dsv4_workspace = model.dsv4_workspace
        self._init_swa_metadata(model)

        # 当前模型没有 C128 层时，不分配或构建这组索引；draft 只检查自身拥有的层。
        if not has_c128_layer:
            return

        from lightllm.models.deepseek_v4.triton_kernel.build_compressed_kv_indices import build_compressed_kv_indices

        c128_compress_ratio = 128
        max_kv_seq_len = self.max_kv_seq_len
        # Replay copies C128 indices into the captured state, so their widths must match.
        if not self.is_prefill and model.graph is not None and model.graph.can_run(self.batch_size, max_kv_seq_len):
            max_kv_seq_len = model.graph.graph_max_len_in_batch
        c128_entries = max(1, max_kv_seq_len // c128_compress_ratio)
        c128_cap = ((c128_entries + 63) // 64) * 64
        self.dsv4_c128_indices = torch.empty((pos.numel(), c128_cap), dtype=torch.int32, device=pos.device)
        self.dsv4_c128_lengths = torch.empty_like(pos, dtype=torch.int32)
        build_compressed_kv_indices(
            self.dsv4_sparse_req_idx,
            self.position_ids,
            self.req_manager.req_to_token_indexs,
            c128_compress_ratio,
            self.dsv4_c128_indices,
            self.dsv4_c128_lengths,
        )

    def _init_swa_metadata(self, model):
        """Build the sliding-window metadata once for this forward."""
        from lightllm.models.deepseek_v4.triton_kernel.build_swa_indices import (
            build_image_visibility,
            build_swa_indices,
        )

        pos = self.position_ids
        has_vision = model.has_vision
        swa_width = self.swa_state.config.window_size
        if has_vision and self.is_prefill:
            swa_width += model.config["vision_max_n_token"]
        self.dsv4_swa_indices = torch.empty((pos.numel(), swa_width), dtype=torch.int32, device=pos.device)
        self.dsv4_swa_lengths = torch.empty_like(pos, dtype=torch.int32)
        if has_vision and self.is_prefill:
            self.dsv4_image_left = torch.zeros_like(pos, dtype=torch.int32)
            self.dsv4_image_right = torch.zeros_like(pos, dtype=torch.int32)
            image_spans = []
            for batch_id, params in enumerate(self.multimodal_params):
                for image in params["images"]:
                    # start_idx includes alignment padding; bidirectional visibility starts at IMAGE_START.
                    image_start = image["start_idx"] + 3 - image["start_idx"] % 4
                    image_spans.append((batch_id, image_start, image["token_num"] - 3))
            if image_spans:
                build_image_visibility(
                    image_spans=torch.tensor(image_spans, dtype=torch.int32).cuda(non_blocking=True),
                    b_q_start_loc=self.b_q_start_loc,
                    b_ready_cache_len=self.b_ready_cache_len,
                    b_q_seq_len=self.b_q_seq_len,
                    image_left=self.dsv4_image_left,
                    image_right=self.dsv4_image_right,
                )
        self.dsv4_swa_write_slots = torch.empty_like(pos, dtype=torch.int32)
        self.dsv4_swa_runtime_write_slots = torch.empty_like(pos, dtype=torch.int32) if self.is_prefill else None
        build_swa_indices(
            token_req_idx=self.dsv4_sparse_req_idx,
            position_ids=self.position_ids,
            swa_state=self.swa_state,
            swa_indices=self.dsv4_swa_indices,
            swa_lengths=self.dsv4_swa_lengths,
            swa_write_slots=self.dsv4_swa_write_slots,
            sliding_window=self.swa_state.config.window_size,
            image_left=self.dsv4_image_left,
            image_right=self.dsv4_image_right,
            prefill_state=self.swa_prefill_workspace,
            swa_runtime_write_slots=self.dsv4_swa_runtime_write_slots,
            token_to_batch_idx=self._dsv4_token_to_batch_idx,
            b_seq_len=self.b_seq_len,
        )

    def init_c4_indices(self, width):
        # Create layer outputs on first use; replay inputs leave them unset, so
        # copy_for_cuda_graph stages only inputs into the captured infer state.
        if self.dsv4_c4_indices is None:
            self.dsv4_c4_indices = torch.empty(
                (self.position_ids.numel(), width), dtype=torch.int32, device=self.position_ids.device
            )
            self.dsv4_c4_lengths = torch.empty_like(self.position_ids, dtype=torch.int32)

    def get_c4_indexer_metadata(self, c4_cap):
        """Build layer-independent scorer inputs once, on the first C4 layer."""
        if self.c4_indexer_metadata is not None:
            return self.c4_indexer_metadata
        import deep_gemm
        from .triton_kernel.build_c4_indexer_page_table import build_c4_indexer_page_table

        valid_len = ((self.position_ids + 1) // 4).to(torch.int32)
        ctx_lens = valid_len.clamp_min(1).view(-1, 1)
        torch.clamp(valid_len, min=1, max=self.dsv4_c4_indices.shape[1], out=self.dsv4_c4_lengths)
        page_table = build_c4_indexer_page_table(
            self.dsv4_sparse_req_idx,
            valid_len,
            c4_cap,
            self.req_manager.req_to_token_indexs,
            self.req_manager.HOLD_REQUEST_ID,
        )
        page_size = self.get_compressed_kv_state(self.first_c4_logical_layer_id).config.block_token_size // 4
        rows_per_chunk = max(1, self.position_ids.numel())
        if self.is_prefill:
            # DeepGEMM rounds the logits width to a multiple of 256.
            aligned_c4_cap = ((c4_cap + 255) // 256) * 256
            rows_per_chunk = max(1, C4_PREFILL_LOGITS_BUDGET_BYTES // (aligned_c4_cap * 4))
        rows_per_chunk = min(rows_per_chunk, paged_mqa_metadata_row_limit(device=ctx_lens.device))
        num_sms = deep_gemm.get_num_sms()
        schedulers = tuple(
            deep_gemm.get_paged_mqa_logits_metadata(ctx_lens[start : start + rows_per_chunk], page_size, num_sms)
            for start in range(0, self.position_ids.numel(), rows_per_chunk)
        )
        self.c4_indexer_metadata = C4IndexerMetadata(
            row_page_table=page_table,
            valid_lengths=valid_len,
            context_lengths=ctx_lens,
            rows_per_chunk=rows_per_chunk,
            schedulers=schedulers,
        )
        return self.c4_indexer_metadata


# --- DeepGEMM paged MQA metadata 的 shared memory 上限 ---
@functools.lru_cache(maxsize=8)
def paged_mqa_metadata_row_limit(device: torch.device) -> int:
    """一次 get_paged_mqa_logits_metadata 能接受的最大行数。

    DeepGEMM 把行数对齐到 32。非 varlen kernel 的静态 shared memory 是 prefix_sum，
    每个对齐行 4 字节；host 另外申请 (3 * aligned + 1) 个 int32 的 dynamic shared memory。
    cuFuncSetAttribute 要求两者之和不超过 device opt-in。只检查动态部分时，16384 行
    的 196612 字节能通过，加上 65536 字节的 prefix_sum 后 H200（opt-in 232448）返回
    CUDA_ERROR_INVALID_VALUE。调用方按这个上限切行，每段单独要一份 scheduler。
    """
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    # (4 * aligned + 1) * 4 字节 = prefix_sum + host 申请的 dynamic shared memory。
    max_smem = torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin
    max_aligned = (max_smem // 4 - 1) // 4
    return max(32, (max_aligned // 32) * 32)
