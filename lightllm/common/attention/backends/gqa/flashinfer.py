"""FlashInfer GQA over the paged cache, unquantized or with a per-tensor FP8 cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import torch
import triton

from lightllm.common.attention.backend import AttentionBackend, AttentionBuildInfo
from lightllm.utils.dist_utils import get_current_device_id
from lightllm.utils.envs_utils import get_env_start_args
from .. import configure_flashinfer_jit_arch
from . import GQAAttConfig, GQAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper


@dataclass(frozen=True)
class FlashInferGQAMetadata:
    """A wrapper planned for the step over the paged cache: NHD, packed and causal in prefill, tensor-core
    with one query per batch row in decode. Page index p addresses cache slots [p * page_size, (p + 1) * page_size).
    """

    wrapper: Union["BatchPrefillWithPagedKVCacheWrapper", "BatchDecodeWithPagedKVCacheWrapper"]
    page_size: int


def _check_gqa_config(att_config: GQAAttConfig) -> None:
    supported = (
        att_config.causal
        and att_config.sliding_window == (-1, -1)
        and att_config.has_default_scale
        and not att_config.has_sinks
        and att_config.kv_quant in (None, "fp8_per_tensor")
        and not att_config.has_alibi
        and not att_config.bidirectional_image_spans
    )
    if not supported:
        raise NotImplementedError(
            "FlashInfer GQA supports only causal attention without sliding window or sinks, "
            "with softmax_scale 1/sqrt(head_dim) and kv_quant None or 'fp8_per_tensor'"
        )


def _page_metadata(infer_state: InferStateInfo, page_size: int, kv_indices: torch.Tensor):
    """Return per-request page offsets and last-page lengths, writing page ids into kv_indices."""
    from lightllm.common.basemodel.triton_kernel.gen_prefill_params import (
        gen_cumsum_pad0_tensor,
    )
    from lightllm.common.basemodel.triton_kernel.repack_kv_index import repack_kv_index

    # A partial final page still counts as one page.
    b_page_len = (infer_state.b_seq_len + (page_size - 1)) // page_size
    page_indptr, _ = gen_cumsum_pad0_tensor(b_page_len, b_page_len)
    kv_last_page_len = infer_state.b_seq_len - (b_page_len - 1) * page_size
    repack_kv_index(
        req_to_token_indexs=infer_state.req_to_token_indexs,
        b_req_idx=infer_state.b_req_idx,
        b_token_len=infer_state.b_seq_len,
        b_page_start_loc=page_indptr[:-1],
        max_token_len=infer_state.max_kv_seq_len,
        out_page_indices=kv_indices,
        page_size=page_size,
    )
    return page_indptr, kv_last_page_len


def _graph_page_indices(numel: int) -> list[torch.Tensor]:
    """One page-index buffer per microbatch, at a fixed address for CUDA graph capture."""
    device = torch.device("cuda", get_current_device_id()) if torch.cuda.is_available() else torch.device("cpu")
    return [torch.empty(numel, dtype=torch.int32, device=device) for _ in range(2)]


class FlashInferGQAPrefillBackend(AttentionBackend[GQAAttConfig, FlashInferGQAMetadata, GQAAttInputs]):
    # --- 类方法 ---
    @classmethod
    def check_att_config_supported(cls, att_config: GQAAttConfig) -> None:
        _check_gqa_config(att_config)

    @classmethod
    def check_runtime_available(cls, att_config: GQAAttConfig) -> None:
        from lightllm.utils.backend_validator import (
            _validate_flashinfer,
            raise_unless_available,
        )

        raise_unless_available(*_validate_flashinfer())

    # --- 构造函数 ---
    def __init__(self, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        super().__init__(att_config=att_config, build_info=build_info)
        config = att_config
        fp8 = config.kv_quant == "fp8_per_tensor"
        # TODO: use the cache's page size once FP8 FlashInfer supports multi-token pages.
        self.page_size = 1 if fp8 else build_info.page_size
        self.max_pages_per_request = triton.cdiv(build_info.max_seq_len, self.page_size)
        # The arguments every plan of this group shares.
        self._plan_args = (
            config.num_heads,
            config.num_kv_heads,
            config.head_dim,
            self.page_size,
        )
        self._dtypes = dict(
            q_data_type=config.dtype,
            kv_data_type=torch.float8_e4m3fn if fp8 else config.dtype,
        )

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashinfer_gqa_prefill"

    @property
    def phase(self) -> str:
        return "prefill"

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        workspace_bytes = get_env_start_args().flashinfer_workspace_size * 1024 * 1024
        if workspace_bytes <= 0:
            raise ValueError("the FlashInfer workspace size (--flashinfer_workspace_size) must be positive")
        configure_flashinfer_jit_arch()
        return workspace_bytes

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferGQAMetadata:
        """Build and plan a prefill wrapper for the step's packed queries and paged cache."""
        workspace = _scratch_tensor(self, infer_state)
        import flashinfer

        q_starts = infer_state.b1_cu_q_seq_len.int()
        kv_indices = torch.empty(
            infer_state.batch_size * self.max_pages_per_request,
            dtype=torch.int32,
            device=infer_state.b_seq_len.device,
        )
        page_indptr, kv_last_page_len = _page_metadata(infer_state, self.page_size, kv_indices)
        wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace,
            qo_indptr_buf=q_starts,
            paged_kv_indptr_buf=page_indptr,
            paged_kv_indices_buf=kv_indices,
            paged_kv_last_page_len_buf=kv_last_page_len,
        )
        wrapper.plan(
            q_starts,
            page_indptr,
            kv_indices,
            kv_last_page_len,
            *self._plan_args,
            causal=True,
            pos_encoding_mode="NONE",
            logits_soft_cap=0.0,
            **self._dtypes,
        )
        return FlashInferGQAMetadata(wrapper=wrapper, page_size=self.page_size)

    def forward(
        self,
        att_metadata: FlashInferGQAMetadata,
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out with q's shape, dtype and device.

        Q/out are contiguous FP16/BF16 tensors on the device of the cache and att_metadata. Cache slots
        form complete pages; the slot stride may include padding (including K/V slices of shared
        storage). Q/K/V are read-only; out must not overlap them or the attention state's buffers. Scratch is
        the planned wrapper's workspace, so forward does not call alloc_func. Decode has one query per
        batch row.
        """
        config, scales = self.att_config, att_inputs.kv_scales
        assert att_inputs.q.dtype == config.dtype, "q does not match the att_config"
        assert (scales is not None) == (
            config.kv_quant is not None
        ), "kv_scales must be given exactly when the att_config has kv_quant"
        k, v = att_inputs.k_cache, att_inputs.v_cache
        k = k.view(-1, att_metadata.page_size, k.shape[1], k.shape[2])
        v = v.view(-1, att_metadata.page_size, v.shape[1], v.shape[2])
        if scales is None:
            att_metadata.wrapper.run(q=att_inputs.q, paged_kv_cache=(k, v), out=out)
        else:
            att_metadata.wrapper.run(
                q=att_inputs.q,
                paged_kv_cache=(
                    k.view(torch.float8_e4m3fn),
                    v.view(torch.float8_e4m3fn),
                ),
                k_scale=scales.k_scale,
                v_scale=scales.v_scale,
                out=out,
            )
        return out


class FlashInferGQADecodeBackend(FlashInferGQAPrefillBackend):
    # --- 构造函数 ---
    def __init__(self, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Keep one page-index buffer per microbatch for batches of up to the CUDA graph batch size."""
        super().__init__(att_config=att_config, build_info=build_info)
        self.max_graph_batch_size = build_info.graph_max_batch_size
        self._page_indices = None
        self._graph_wrappers: dict[tuple[int, int], tuple] = {}

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "flashinfer_gqa_decode"

    @property
    def phase(self) -> str:
        return "decode"

    # --- 缓冲 ---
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
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferGQAMetadata:
        """Build the attention state, planning FlashInfer's decode wrapper for this step.

        Each row is planned as its own request, so speculative decode rows need no regrouping. A
        CUDA graph step keeps one wrapper per (microbatch, batch size) whose index buffers the graph
        captured. Its replay steps rewrite those buffers in place and re-plan it with fast_decode_plan,
        which schedules every request as if it had the step's longest length.
        """
        workspace = _scratch_tensor(self, infer_state)
        import flashinfer
        from flashinfer.decode import fast_decode_plan

        page_indices_capacity = infer_state.batch_size * self.max_pages_per_request
        if infer_state.batch_size <= self.max_graph_batch_size:
            kv_indices = self._fixed_page_indices(infer_state)
        else:
            # Captured wrappers must read the fixed per-microbatch buffer.
            assert not infer_state.uses_cuda_graph, "CUDA graph batches must fit the page-index buffers"
            kv_indices = torch.empty(
                page_indices_capacity,
                dtype=torch.int32,
                device=infer_state.b_seq_len.device,
            )
        page_indptr, kv_last_page_len = _page_metadata(infer_state, self.page_size, kv_indices)

        key = (infer_state.microbatch_index, infer_state.batch_size)
        captured = self._graph_wrappers.get(key) if infer_state.uses_cuda_graph else None
        if captured is not None:
            wrapper, captured_starts, captured_last_page_len = captured
            captured_starts.copy_(page_indptr)
            captured_last_page_len.copy_(kv_last_page_len)
            pages_per_request = triton.cdiv(infer_state.max_kv_seq_len, self.page_size)
            uniform_kv_indptr_cpu = (
                torch.arange(infer_state.batch_size + 1, dtype=torch.int32, device="cpu") * pages_per_request
            )
            fast_decode_plan(
                wrapper,
                captured_starts,
                kv_indices,
                captured_last_page_len,
                *self._plan_args,
                **self._dtypes,
                non_blocking=True,
                global_override_indptr_cpu=uniform_kv_indptr_cpu,
            )
            return FlashInferGQAMetadata(wrapper=wrapper, page_size=self.page_size)

        wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "NHD",
            use_cuda_graph=True,
            use_tensor_cores=True,
            paged_kv_indptr_buffer=page_indptr,
            paged_kv_indices_buffer=kv_indices,
            paged_kv_last_page_len_buffer=kv_last_page_len,
        )
        wrapper.plan(
            page_indptr,
            kv_indices,
            kv_last_page_len,
            *self._plan_args,
            **self._dtypes,
            non_blocking=True,
        )
        if infer_state.uses_cuda_graph:
            self._graph_wrappers[key] = (wrapper, page_indptr, kv_last_page_len)
        return FlashInferGQAMetadata(wrapper=wrapper, page_size=self.page_size)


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
