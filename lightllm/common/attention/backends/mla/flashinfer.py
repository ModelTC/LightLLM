"""FlashInfer MLA: ragged prefill over expanded keys and values, paged decode over the latent cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import triton

from lightllm.common.attention.backend import AttentionBackend, AttentionBuildInfo
from lightllm.utils.dist_utils import get_current_device_id
from .. import configure_flashinfer_jit_arch
from . import (
    MLADecodeAttConfig,
    MLADecodeAttInputs,
    MLAPrefillAttConfig,
    MLAPrefillAttInputs,
    expand_mla_keys,
)

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

# FlashInfer MLA's workspace has a fixed size, separate from the GQA one (--flashinfer_workspace_size).
_WORKSPACE_BYTES = 256 * 1024 * 1024


def _graph_page_indices(numel: int) -> list[torch.Tensor]:
    """One page-index buffer per microbatch, at a fixed address for CUDA graph capture."""
    device = torch.device("cuda", get_current_device_id()) if torch.cuda.is_available() else torch.device("cpu")
    return [torch.empty(numel, dtype=torch.int32, device=device) for _ in range(2)]


@dataclass(frozen=True)
class FlashInferMLADecodeMetadata:
    """A planned paged MLA wrapper with one query row per request; page index p addresses cache slots
    [p * page_size, (p + 1) * page_size)."""

    wrapper: "BatchMLAPagedAttentionWrapper"
    page_size: int


class FlashInferMLAPrefillBackend(
    AttentionBackend[MLAPrefillAttConfig, "BatchPrefillWithRaggedKVCacheWrapper", MLAPrefillAttInputs]
):
    """The attention state is a causal ragged-KV wrapper planned over the step's expanded keys and values."""

    # --- 类方法 ---
    @classmethod
    def check_att_config_supported(cls, att_config: MLAPrefillAttConfig) -> None:
        if not att_config.causal:
            raise NotImplementedError("FlashInfer MLA prefill supports only causal attention")

    @classmethod
    def check_runtime_available(cls, att_config: MLAPrefillAttConfig) -> None:
        from lightllm.utils.backend_validator import (
            _validate_flashinfer,
            raise_unless_available,
        )

        raise_unless_available(*_validate_flashinfer())

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashinfer_mla_prefill"

    @property
    def phase(self) -> str:
        return "prefill"

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> "BatchPrefillWithRaggedKVCacheWrapper":
        """Plan a fresh wrapper for the step's query and kv offsets."""
        workspace = _scratch_tensor(self, infer_state)
        import flashinfer

        config = self.att_config
        wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        wrapper.plan(
            qo_indptr=infer_state.b1_cu_q_seq_len.int(),
            kv_indptr=infer_state.b1_cu_kv_seq_len.int(),
            num_qo_heads=config.num_heads,
            num_kv_heads=config.num_heads,
            head_dim_qk=config.qk_nope_head_dim + config.qk_rope_head_dim,
            head_dim_vo=config.v_head_dim,
            q_data_type=config.dtype,
            causal=True,
            sm_scale=config.softmax_scale,
        )
        return wrapper

    def forward(
        self,
        att_metadata: "BatchPrefillWithRaggedKVCacheWrapper",
        att_inputs: MLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [query_tokens, num_heads, v_head_dim]; keys are expanded into alloc_func scratch."""
        att_metadata.run(att_inputs.q, expand_mla_keys(att_inputs, alloc_func), att_inputs.v, out=out)
        return out


class FlashInferMLADecodeBackend(AttentionBackend[MLADecodeAttConfig, FlashInferMLADecodeMetadata, MLADecodeAttInputs]):
    # --- 类方法 ---
    @classmethod
    def check_att_config_supported(cls, att_config: MLADecodeAttConfig) -> None:
        # Each query row reads its own request prefix, which is causal across a request's rows.
        if not att_config.causal:
            raise NotImplementedError("FlashInfer MLA decode supports only causal attention")

    @classmethod
    def check_runtime_available(cls, att_config: MLADecodeAttConfig) -> None:
        from lightllm.utils.backend_validator import (
            _validate_flashinfer,
            raise_unless_available,
        )

        raise_unless_available(*_validate_flashinfer())

    # --- 构造函数 ---
    def __init__(self, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo) -> None:
        """Keep one page-index buffer per microbatch for batches of up to the CUDA graph batch size."""
        super().__init__(att_config=att_config, build_info=build_info)
        self.page_size = build_info.page_size
        self.max_pages_per_request = triton.cdiv(build_info.max_seq_len, self.page_size)
        self.max_graph_batch_size = build_info.graph_max_batch_size
        self._page_indices = None
        self._graph_wrappers: dict[tuple[int, int], tuple] = {}

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashinfer_mla_decode"

    @property
    def phase(self) -> str:
        return "decode"

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

    def get_reused_buffer_bytes(self) -> int:
        return 2 * self.max_graph_batch_size * self.max_pages_per_request * torch.int32.itemsize

    def _fixed_page_indices(self, infer_state: InferStateInfo) -> torch.Tensor:
        """Page indices written once per step. The reused slice is cut on first use.

        A step with no initialized manager keeps its own buffers.
        """
        capacity = infer_state.batch_size * self.max_pages_per_request
        stride = self.max_graph_batch_size * self.max_pages_per_request
        region = _shared_reused_region(self, infer_state)
        if region is not None:
            start = infer_state.microbatch_index * stride
            return region.view(torch.int32)[start : start + capacity]
        if self._page_indices is None:
            self._page_indices = _graph_page_indices(numel=stride)
        return self._page_indices[infer_state.microbatch_index][:capacity]

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferMLADecodeMetadata:
        """Plan the step's wrapper; every query row is its own request.

        A CUDA graph step keeps one wrapper per (microbatch, batch size). The first build plans it
        on the host. Replays copy this step's indptr into the buffers that wrapper captured, then
        refill its plan tables on the GPU.
        """
        workspace = _scratch_tensor(self, infer_state)
        import flashinfer
        from lightllm.common.basemodel.triton_kernel.flashinfer_mla_plan import (
            fill_mla_decode_plan_for_cuda_graph,
        )
        from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
            gen_cumsum_pad0_tensor,
        )
        from lightllm.common.basemodel.triton_kernel.repack_kv_index import (
            repack_kv_index,
        )

        config, page_size = self.att_config, self.page_size
        device = infer_state.b_seq_len.device
        # A partial final page still counts as one page.
        b_page_len = (infer_state.b_seq_len + (page_size - 1)) // page_size
        page_indptr, _ = gen_cumsum_pad0_tensor(b_page_len, b_page_len)
        page_indices_capacity = infer_state.batch_size * self.max_pages_per_request
        if infer_state.batch_size <= self.max_graph_batch_size:
            kv_indices = self._fixed_page_indices(infer_state)
        else:
            # Captured wrappers must read the fixed per-microbatch buffer.
            assert not infer_state.uses_cuda_graph, "CUDA graph batches must fit the page-index buffers"
            kv_indices = torch.empty(page_indices_capacity, dtype=torch.int32, device=device)
        q_indptr = torch.arange(infer_state.batch_size + 1, dtype=torch.int32, device=device)
        key = (infer_state.microbatch_index, infer_state.batch_size)
        captured = self._graph_wrappers.get(key) if infer_state.uses_cuda_graph else None
        if captured is not None:
            _wrapper, captured_page_indptr, captured_q_indptr = captured
            captured_page_indptr.copy_(page_indptr)
            captured_q_indptr.copy_(q_indptr)
            page_indptr, q_indptr = captured_page_indptr, captured_q_indptr
        repack_kv_index(
            req_to_token_indexs=infer_state.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_token_len=infer_state.b_seq_len,
            b_page_start_loc=page_indptr[:-1],
            max_token_len=infer_state.max_kv_seq_len,
            out_page_indices=kv_indices,
            page_size=page_size,
        )
        wrapper = captured[0] if captured is not None else None
        if wrapper is not None:
            # Prefer the GPU-generated split plan for long decode; exact non-split for short decode.
            fill_mla_decode_plan_for_cuda_graph(
                decode_wrapper=wrapper,
                kv_page_indptr=page_indptr,
                kv_lens=infer_state.b_seq_len,
                batch_size=infer_state.batch_size,
                num_heads=config.num_heads,
                max_kv_len=infer_state.max_kv_seq_len,
            )
            return FlashInferMLADecodeMetadata(wrapper=wrapper, page_size=page_size)
        wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
            workspace,
            use_cuda_graph=True,
            qo_indptr=q_indptr,
            kv_indices=kv_indices,
            kv_indptr=page_indptr,
            kv_len_arr=infer_state.b_seq_len,
        )
        wrapper.plan(
            q_indptr,
            page_indptr,
            kv_indices,
            infer_state.b_seq_len,
            config.num_heads,
            config.kv_lora_rank,
            config.qk_rope_head_dim,
            page_size,
            # Each row is its own request, so causality across a request's rows comes from the lengths.
            False,
            config.softmax_scale,
            config.dtype,
            config.dtype,
        )
        if infer_state.uses_cuda_graph:
            self._graph_wrappers[key] = (wrapper, page_indptr, q_indptr)
        return FlashInferMLADecodeMetadata(wrapper=wrapper, page_size=page_size)

    def forward(
        self,
        att_metadata: FlashInferMLADecodeMetadata,
        att_inputs: MLADecodeAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q_nope's shape; the planned workspace holds the scratch."""
        config = self.att_config
        kv, rank, page_size = (
            att_inputs.kv_cache,
            config.kv_lora_rank,
            att_metadata.page_size,
        )
        att_metadata.wrapper.run(
            att_inputs.q_nope,
            att_inputs.q_rope,
            kv[:, :, :rank].view(-1, page_size, 1, rank),
            kv[:, :, rank:].view(-1, page_size, 1, config.qk_rope_head_dim),
            out=out,
            return_lse=False,
        )
        return out


def _shared_reused_region(backend, infer_state: "InferStateInfo") -> Optional[torch.Tensor]:
    """The slice this backend takes on first use, after the reused tensor exists.

    No manager, or a manager whose workspace is not initialized, returns None so a unit test can
    allocate its own buffer. An initialized workspace without this buffer is a production error.
    """
    region = getattr(backend, "_reused_span", None)
    if region is not None:
        return region
    manager = getattr(infer_state, "attention_backend_manager", None)
    if manager is None or not manager._workspace_initialized:
        return None
    if manager._reused is None:
        raise RuntimeError(f"{backend.name} has no reused buffer after the attention workspace was initialized")
    nbytes = backend.get_reused_buffer_bytes()
    if nbytes <= 0:
        raise RuntimeError(f"{backend.name} has no reused buffer after the attention workspace was initialized")
    region = manager.alloc_reused_bytes(nbytes=nbytes)
    backend._reused_span = region
    return region


def _scratch_tensor(backend, infer_state: "InferStateInfo") -> torch.Tensor:
    """This backend's prefix of the scratch tensor it asks from the manager."""
    workspace = infer_state.attention_backend_manager.scratch_tensor()
    own = backend.get_scratch_buffer_bytes()
    if workspace.numel() > own:
        return workspace[:own]
    return workspace
