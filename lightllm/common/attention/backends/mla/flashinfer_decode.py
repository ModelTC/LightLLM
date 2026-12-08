"""FlashInfer MLA decode。读分页的 latent cache，每个请求一行 query。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import os

import torch
import triton

from lightllm.common.attention.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from .. import configure_flashinfer_jit_arch
from . import MLADecodeAttConfig, MLADecodeAttInputs, MLAPrefillAttConfig, MLAPrefillAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.mla import BatchMLAPagedAttentionWrapper
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

# FlashInfer MLA 的 workspace 大小固定，和 GQA 的 --flashinfer_workspace_size 分开。

_WORKSPACE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class FlashInferMLADecodeMetadata:
    """已经 plan 好的分页 MLA wrapper。每个请求一行 query。"""

    # 这一步的分页 MLA wrapper。页号 p 对应 cache 槽 [p * infer_page_size, (p + 1) * infer_page_size)。
    wrapper: "BatchMLAPagedAttentionWrapper"
    # kernel 读 cache 用的页大小。外部分配页是 backend.page_size。
    infer_page_size: int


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
        """decode 的页号是复用缓冲的前缀，长度按 decode 行容量计算。"""
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.page_size = build_info.page_size
        raw = os.getenv("LIGHTLLM_INFER_PAGE_SIZE")
        self.infer_page_size = int(raw) if raw else self.page_size
        assert self.page_size % self.infer_page_size == 0, (
            "infer_page_size must divide page_size, "
            f"got page_size={self.page_size}, infer_page_size={self.infer_page_size}"
        )
        self.max_pages_per_request = triton.cdiv(build_info.max_seq_len, self.infer_page_size)
        self.max_decode_rows = build_info.max_decode_rows
        self._graph_wrappers: dict[int, tuple] = {}

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """一份 workspace。overlap 的另一个 microbatch 在 reset 之后复用它，所以不再另算一份。"""
        configure_flashinfer_jit_arch()
        return _WORKSPACE_BYTES

    def get_reused_buffer_bytes(self) -> int:
        """这个 microbatch 的页号切段占用的字节数。"""
        return self.max_decode_rows * self.max_pages_per_request * torch.int32.itemsize

    def _fixed_page_indices(self, infer_state: InferStateInfo) -> torch.Tensor:
        """这一步的页号。decode 行缓冲按 int32 查看后的前缀。"""
        stride = self.max_decode_rows * self.max_pages_per_request
        capacity = infer_state.batch_size * self.max_pages_per_request
        assert (
            capacity <= stride
        ), f"decode batch {infer_state.batch_size} exceeds the page-index capacity {self.max_decode_rows}"
        flat = infer_state.attention_backend_manager.alloc_reused_bytes(nbytes=stride * torch.int32.itemsize)
        return flat.view(dtype=torch.int32)[:capacity]

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FlashInferMLADecodeMetadata:
        """给这一步的 wrapper 做 plan。每一行 query 是自己的请求。

        CUDA graph 步按 batch 大小保留一个 wrapper。另一个 microbatch 是另一个实例。
        第一次在 host 上 plan。回放时把这一步的 indptr 拷进 wrapper 捕获的缓冲，再在 GPU 上重填 plan 表。
        """
        from lightllm.common.basemodel.infer_struct import GraphMode

        # 另一个 microbatch 稍后在同一条 stream 上跑，所以复用这份 workspace。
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

        config, infer_page_size = self.att_config, self.infer_page_size
        device = infer_state.b_seq_len.device
        # 最后不满一页也算一页。
        b_page_len = (infer_state.b_seq_len + (infer_page_size - 1)) // infer_page_size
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
            page_size=infer_page_size,
        )
        wrapper = captured[0] if captured is not None else None
        if wrapper is not None:
            # 长 decode 优先用 GPU 生成的分段 plan；短 decode 用精确的非分段 plan。
            fill_mla_decode_plan_for_cuda_graph(
                decode_wrapper=wrapper,
                kv_page_indptr=page_indptr,
                kv_lens=infer_state.b_seq_len,
                batch_size=infer_state.batch_size,
                num_heads=config.num_heads,
                max_kv_len=infer_state.max_kv_seq_len,
            )
            return FlashInferMLADecodeMetadata(wrapper=wrapper, infer_page_size=infer_page_size)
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
            infer_page_size,
            # 每一行是自己的请求，行与行之间的因果由长度给出。
            False,
            config.softmax_scale,
            config.dtype,
            config.dtype,
        )
        if infer_state.graph_mode is not GraphMode.EAGER:
            self._graph_wrappers[key] = (wrapper, page_indptr, q_indptr)
        return FlashInferMLADecodeMetadata(wrapper=wrapper, infer_page_size=infer_page_size)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FlashInferMLADecodeMetadata,
        att_inputs: MLADecodeAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入 out 并返回。out 与 q_nope 同形状。临时存储放在已经 plan 好的 workspace 里。"""
        config = self.att_config
        kv, rank, infer_page_size = (
            att_inputs.kv_cache,
            config.kv_lora_rank,
            att_metadata.infer_page_size,
        )
        att_metadata.wrapper.run(
            att_inputs.q_nope,
            att_inputs.q_rope,
            kv[:, :, :rank].view(-1, infer_page_size, 1, rank),
            kv[:, :, rank:].view(-1, infer_page_size, 1, config.qk_rope_head_dim),
            out=out,
            return_lse=False,
        )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        # 每一行 query 只读自己请求的前缀，一个请求的多行之间是因果的。
        if not att_config.causal:
            raise NotImplementedError("FlashInfer MLA decode supports only causal attention")

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo) -> None:
        """用这份 AttConfig 跑一行 query 的 FlashInfer 分页 MLA decode。"""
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
            # 每一行是自己的请求，行与行之间的因果由长度给出。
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
