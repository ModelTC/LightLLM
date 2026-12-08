"""FlashInfer GQA over the paged cache, unquantized or with a per-tensor FP8 cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Union

import torch
import triton

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.basemodel.infer_struct import GraphMode
from lightllm.utils.envs_utils import get_env_start_args
from .. import configure_flashinfer_jit_arch
from . import GQAAttConfig, GQAAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper


def _init_flashinfer_gqa(backend, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
    """Page size and the plan arguments shared by this group's prefill and decode."""
    fp8 = att_config.kv_quant == "fp8_per_tensor"
    # TODO: use the cache's page size once FP8 FlashInfer supports multi-token pages.
    backend.page_size = 1 if fp8 else build_info.page_size
    backend.max_pages_per_request = triton.cdiv(build_info.max_seq_len, backend.page_size)
    backend._plan_args = (
        att_config.num_heads,
        att_config.num_kv_heads,
        att_config.head_dim,
        backend.page_size,
    )
    backend._dtypes = dict(
        q_data_type=att_config.dtype,
        kv_data_type=torch.float8_e4m3fn if fp8 else att_config.dtype,
    )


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
        req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
        b_req_idx=infer_state.b_req_idx,
        b_token_len=infer_state.b_seq_len,
        b_page_start_loc=page_indptr[:-1],
        max_token_len=infer_state.max_kv_seq_len,
        out_page_indices=kv_indices,
        page_size=page_size,
    )
    return page_indptr, kv_last_page_len


class FlashInferGQAPrefillBackend(PrefillAttentionBackend[GQAAttConfig, FlashInferGQAMetadata, GQAAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: GQAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        _init_flashinfer_gqa(self, att_config, build_info)

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """One workspace. Overlap's other microbatch reuses it after reset, so it is not added again."""
        workspace_bytes = get_env_start_args().flashinfer_workspace_size * 1024 * 1024
        if workspace_bytes <= 0:
            raise ValueError("the FlashInfer workspace size (--flashinfer_workspace_size) must be positive")
        configure_flashinfer_jit_arch()
        return workspace_bytes

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferGQAMetadata:
        """Build and plan a prefill wrapper for the step's packed queries and paged cache."""
        # The other microbatch runs later on the same stream, so it reuses this workspace.
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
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
        infer_state: InferStateInfo,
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

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        _check_gqa_config(att_config)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one request of this AttConfig through FlashInfer paged prefill."""
        configure_flashinfer_jit_arch()
        import flashinfer

        page_size = 1 if att_config.kv_quant is not None else build_info.page_size
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        kv_dtype = torch.float8_e4m3fn if att_config.kv_quant is not None else att_config.dtype
        q = torch.randn(page_size, heads, dim, dtype=att_config.dtype, device="cuda")
        k = torch.randn(1, page_size, kv_heads, dim, device="cuda").to(kv_dtype)
        v = torch.randn(1, page_size, kv_heads, dim, device="cuda").to(kv_dtype)
        qo = torch.tensor([0, page_size], dtype=torch.int32, device="cuda")
        page_indptr = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kv_indices = torch.zeros(1, dtype=torch.int32, device="cuda")
        last_page = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace,
            qo_indptr_buf=qo,
            paged_kv_indptr_buf=page_indptr,
            paged_kv_indices_buf=kv_indices,
            paged_kv_last_page_len_buf=last_page,
        )
        wrapper.plan(
            qo,
            page_indptr,
            kv_indices,
            last_page,
            heads,
            kv_heads,
            dim,
            page_size,
            causal=True,
            pos_encoding_mode="NONE",
            logits_soft_cap=0.0,
            q_data_type=att_config.dtype,
            kv_data_type=kv_dtype,
        )
        out = torch.empty_like(q)
        if att_config.kv_quant is None:
            wrapper.run(q=q, paged_kv_cache=(k, v), out=out)
        else:
            wrapper.run(q=q, paged_kv_cache=(k, v), k_scale=1.0, v_scale=1.0, out=out)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")


class FlashInferGQADecodeBackend(DecodeAttentionBackend[GQAAttConfig, FlashInferGQAMetadata, GQAAttInputs]):
    # Prefill and decode run the same wrapper; only the plan differs.
    forward = FlashInferGQAPrefillBackend.forward

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: GQAAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """Decode page indices are a prefix of the reused buffer, sized to the decode row capacity."""
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        _init_flashinfer_gqa(self, att_config, build_info)
        self.max_decode_rows = build_info.max_decode_rows
        self._graph_wrappers: dict[int, tuple] = {}

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """One workspace. Overlap's other microbatch reuses it after reset, so it is not added again."""
        workspace_bytes = get_env_start_args().flashinfer_workspace_size * 1024 * 1024
        if workspace_bytes <= 0:
            raise ValueError("the FlashInfer workspace size (--flashinfer_workspace_size) must be positive")
        configure_flashinfer_jit_arch()
        return workspace_bytes

    def get_reused_buffer_bytes(self) -> int:
        """Bytes of this microbatch's page-index cut."""
        return self.max_decode_rows * self.max_pages_per_request * torch.int32.itemsize

    def _fixed_page_indices(self, infer_state: InferStateInfo) -> torch.Tensor:
        """This step's page indices, a prefix of the decode-row buffer viewed as int32."""
        stride = self.max_decode_rows * self.max_pages_per_request
        capacity = infer_state.batch_size * self.max_pages_per_request
        if capacity > stride:
            raise RuntimeError(
                f"decode batch {infer_state.batch_size} exceeds the page-index capacity {self.max_decode_rows}"
            )
        flat = infer_state.attention_backend_manager.alloc_reused_bytes(nbytes=stride * torch.int32.itemsize)
        return flat.view(dtype=torch.int32)[:capacity]

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferGQAMetadata:
        """Build the attention state, planning FlashInfer's decode wrapper for this step.

        Each row is planned as its own request, so speculative decode rows need no regrouping. A
        CUDA graph step keeps one wrapper per batch size. The other microbatch is another instance.
        Replay rewrites that wrapper's buffers in place and re-plans it with fast_decode_plan,
        which schedules every request as if it had the step's longest length.
        """
        # The other microbatch runs later on the same stream, so it reuses this workspace.
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
        import flashinfer
        from flashinfer.decode import fast_decode_plan

        kv_indices = self._fixed_page_indices(infer_state)
        page_indptr, kv_last_page_len = _page_metadata(infer_state, self.page_size, kv_indices)

        key = infer_state.batch_size
        captured = self._graph_wrappers.get(key) if infer_state.graph_mode is not GraphMode.EAGER else None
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
        if infer_state.graph_mode is not GraphMode.EAGER:
            self._graph_wrappers[key] = (wrapper, page_indptr, kv_last_page_len)
        return FlashInferGQAMetadata(wrapper=wrapper, page_size=self.page_size)

    # --- 配置检查 ---
    check_att_config_supported = FlashInferGQAPrefillBackend.check_att_config_supported

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one query row of this AttConfig through FlashInfer decode."""
        configure_flashinfer_jit_arch()
        import flashinfer

        page_size = 1 if att_config.kv_quant is not None else build_info.page_size
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        kv_dtype = torch.float8_e4m3fn if att_config.kv_quant is not None else att_config.dtype
        q = torch.randn(1, heads, dim, dtype=att_config.dtype, device="cuda")
        k = torch.randn(1, page_size, kv_heads, dim, device="cuda").to(kv_dtype)
        v = torch.randn(1, page_size, kv_heads, dim, device="cuda").to(kv_dtype)
        page_indptr = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kv_indices = torch.zeros(1, dtype=torch.int32, device="cuda")
        last_page = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            workspace,
            "NHD",
            use_cuda_graph=True,
            use_tensor_cores=True,
            paged_kv_indptr_buffer=page_indptr,
            paged_kv_indices_buffer=kv_indices,
            paged_kv_last_page_len_buffer=last_page,
        )
        wrapper.plan(
            page_indptr,
            kv_indices,
            last_page,
            heads,
            kv_heads,
            dim,
            page_size,
            q_data_type=att_config.dtype,
            kv_data_type=kv_dtype,
            non_blocking=True,
        )
        out = torch.empty_like(q)
        if att_config.kv_quant is None:
            wrapper.run(q=q, paged_kv_cache=(k, v), out=out)
        else:
            wrapper.run(q=q, paged_kv_cache=(k, v), k_scale=1.0, v_scale=1.0, out=out)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
