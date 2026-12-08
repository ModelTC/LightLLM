"""FlashInfer MLA: ragged prefill over expanded keys and values, paged decode over the latent cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.basemodel.infer_struct import GraphMode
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


@dataclass(frozen=True)
class FlashInferMLADecodeMetadata:
    """A planned paged MLA wrapper with one query row per request; page index p addresses cache slots
    [p * page_size, (p + 1) * page_size)."""

    wrapper: "BatchMLAPagedAttentionWrapper"
    page_size: int


class FlashInferMLAPrefillBackend(
    PrefillAttentionBackend[MLAPrefillAttConfig, "BatchPrefillWithRaggedKVCacheWrapper", MLAPrefillAttInputs]
):
    """The attention state is a causal ragged-KV wrapper planned over the step's expanded keys and values."""

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """One workspace. Overlap's other microbatch reuses it after reset, so it is not added again."""
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> "BatchPrefillWithRaggedKVCacheWrapper":
        """Plan a fresh wrapper for the step's query and kv offsets."""
        # The other microbatch runs later on the same stream, so it reuses this workspace.
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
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
        infer_state: InferStateInfo,
        att_metadata: "BatchPrefillWithRaggedKVCacheWrapper",
        att_inputs: MLAPrefillAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """Fill and return out [query_tokens, num_heads, v_head_dim]; keys are expanded into alloc_func scratch."""
        att_metadata.run(att_inputs.q, expand_mla_keys(att_inputs, alloc_func), att_inputs.v, out=out)
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        if not att_config.causal:
            raise NotImplementedError("FlashInfer MLA prefill supports only causal attention")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls, role: str, att_config: MLAPrefillAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        """Run one request of this AttConfig through FlashInfer ragged MLA prefill."""
        configure_flashinfer_jit_arch()
        import flashinfer

        tokens, heads = 4, att_config.num_heads
        qk_dim = att_config.qk_nope_head_dim + att_config.qk_rope_head_dim
        q = torch.randn(tokens, heads, qk_dim, dtype=att_config.dtype, device="cuda")
        k_nope = torch.randn(
            tokens,
            heads,
            att_config.qk_nope_head_dim,
            dtype=att_config.dtype,
            device="cuda",
        )
        k_rope = torch.randn(
            tokens,
            1,
            att_config.qk_rope_head_dim,
            dtype=att_config.dtype,
            device="cuda",
        )
        v = torch.randn(tokens, heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
        workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD")
        wrapper.plan(
            qo_indptr=cu,
            kv_indptr=cu,
            num_qo_heads=heads,
            num_kv_heads=heads,
            head_dim_qk=qk_dim,
            head_dim_vo=att_config.v_head_dim,
            q_data_type=att_config.dtype,
            causal=True,
            sm_scale=att_config.softmax_scale,
        )
        out = torch.empty(tokens, heads, att_config.v_head_dim, dtype=att_config.dtype, device="cuda")
        wrapper.run(
            q,
            expand_mla_keys(MLAPrefillAttInputs(q=q, k_nope=k_nope, k_rope=k_rope, v=v), torch.empty),
            v,
            out=out,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")


class FlashInferMLADecodeBackend(
    DecodeAttentionBackend[MLADecodeAttConfig, FlashInferMLADecodeMetadata, MLADecodeAttInputs]
):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: MLADecodeAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """Decode page indices are a prefix of the reused buffer, sized to the decode row capacity."""
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.page_size = build_info.page_size
        self.max_pages_per_request = triton.cdiv(build_info.max_seq_len, self.page_size)
        self.max_decode_rows = build_info.max_decode_rows
        self._graph_wrappers: dict[int, tuple] = {}

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """One workspace. Overlap's other microbatch reuses it after reset, so it is not added again."""
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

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
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferMLADecodeMetadata:
        """Plan the step's wrapper; every query row is its own request.

        A CUDA graph step keeps one wrapper per batch size. The other microbatch is another instance.
        The first build plans it on the host. Replays copy this step's indptr into the buffers that
        wrapper captured, then
        refill its plan tables on the GPU.
        """
        # The other microbatch runs later on the same stream, so it reuses this workspace.
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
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
        kv_indices = self._fixed_page_indices(infer_state)
        q_indptr = torch.arange(infer_state.batch_size + 1, dtype=torch.int32, device=device)
        key = infer_state.batch_size
        captured = self._graph_wrappers.get(key) if infer_state.graph_mode is not GraphMode.EAGER else None
        if captured is not None:
            _wrapper, captured_page_indptr, captured_q_indptr = captured
            captured_page_indptr.copy_(page_indptr)
            captured_q_indptr.copy_(q_indptr)
            page_indptr, q_indptr = captured_page_indptr, captured_q_indptr
        repack_kv_index(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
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
        if infer_state.graph_mode is not GraphMode.EAGER:
            self._graph_wrappers[key] = (wrapper, page_indptr, q_indptr)
        return FlashInferMLADecodeMetadata(wrapper=wrapper, page_size=page_size)

    def forward(
        self,
        infer_state: InferStateInfo,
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

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        # Each query row reads its own request prefix, which is causal across a request's rows.
        if not att_config.causal:
            raise NotImplementedError("FlashInfer MLA decode supports only causal attention")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo) -> None:
        """Run one query row of this AttConfig through FlashInfer paged MLA decode."""
        configure_flashinfer_jit_arch()
        import flashinfer

        page_size = build_info.page_size
        heads, rank, rope = (
            att_config.num_heads,
            att_config.kv_lora_rank,
            att_config.qk_rope_head_dim,
        )
        q_nope = torch.randn(1, heads, rank, dtype=att_config.dtype, device="cuda")
        q_rope = torch.randn(1, heads, rope, dtype=att_config.dtype, device="cuda")
        kv = torch.randn(page_size, 1, rank + rope, dtype=att_config.dtype, device="cuda")
        q_indptr = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        page_indptr = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        kv_indices = torch.zeros(1, dtype=torch.int32, device="cuda")
        kv_lens = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
            workspace,
            use_cuda_graph=True,
            qo_indptr=q_indptr,
            kv_indices=kv_indices,
            kv_indptr=page_indptr,
            kv_len_arr=kv_lens,
        )
        wrapper.plan(
            q_indptr,
            page_indptr,
            kv_indices,
            kv_lens,
            heads,
            rank,
            rope,
            page_size,
            # Each row is its own request, so causality across a request's rows comes from the lengths.
            False,
            att_config.softmax_scale,
            att_config.dtype,
            att_config.dtype,
        )
        out = torch.empty_like(q_nope)
        wrapper.run(
            q_nope,
            q_rope,
            kv[:, :, :rank].view(-1, page_size, 1, rank),
            kv[:, :, rank:].view(-1, page_size, 1, rope),
            out=out,
            return_lse=False,
        )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
