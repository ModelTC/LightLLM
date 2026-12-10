"""FlashInfer GQA decode。整份 cache 一份 FP8 scale。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import triton

from lightllm.common.attention_backend.backend import AttentionBuildInfo, DecodeAttentionBackend
from lightllm.common.attention_backend.backends.gqa.gqa_fp8kv import FP8KVAttConfig, FP8KVAttInputs
from lightllm.utils.envs_utils import get_env_start_args
from ... import configure_flashinfer_jit_arch
from ..utils import flashinfer_page_metadata
from .utils import check_fp8_flashinfer_config

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper


@dataclass(frozen=True)
class FP8FlashInferGQADecodeMetadata:
    """这一步 plan 好的 decode wrapper。tensor core，每个 batch 行一条 query。页大小为 1。

    页号 p 对应槽 [p * page_size, (p + 1) * page_size)。
    """

    # FlashInfer 的 decode wrapper。
    wrapper: "BatchDecodeWithPagedKVCacheWrapper"
    # kernel 读 cache 用的页大小。外部分配页是 backend.page_size。
    infer_page_size: int


class FP8FlashInferGQADecodeBackend(
    DecodeAttentionBackend[FP8KVAttConfig, FP8FlashInferGQADecodeMetadata, FP8KVAttInputs]
):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: FP8KVAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        """decode 的页下标是复用缓冲的前缀，长度按 decode 行容量计。"""
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.page_size = build_info.page_size
        self.infer_page_size = 1
        assert self.page_size % self.infer_page_size == 0, (
            "infer_page_size must divide page_size, "
            f"got page_size={self.page_size}, infer_page_size={self.infer_page_size}"
        )
        self.max_pages_per_request = triton.cdiv(build_info.max_seq_len, self.infer_page_size)
        self._plan_args = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
            self.infer_page_size,
        )
        self._dtypes = dict(q_data_type=att_config.dtype, kv_data_type=torch.float8_e4m3fn)
        self.max_decode_rows = build_info.max_decode_rows
        self._graph_wrappers: dict[int, tuple] = {}

    # --- 缓冲 ---
    def get_scratch_buffer_bytes(self) -> int:
        """一份 workspace。另一个 microbatch 在 reset 之后接着用，所以不重复计入。"""
        workspace_bytes = get_env_start_args().flashinfer_workspace_size * 1024 * 1024
        if workspace_bytes <= 0:
            raise ValueError("the FlashInfer workspace size (--flashinfer_workspace_size) must be positive")
        configure_flashinfer_jit_arch()
        return workspace_bytes

    def get_reused_buffer_bytes(self) -> int:
        """这一 microbatch 页下标那一段的字节数。"""
        return self.max_decode_rows * self.max_pages_per_request * torch.int32.itemsize

    def _fixed_page_indices(self, infer_state: InferStateInfo) -> torch.Tensor:
        """这一步的页下标。decode 行缓冲按 int32 看，取前面这一段。"""
        stride = self.max_decode_rows * self.max_pages_per_request
        capacity = infer_state.batch_size * self.max_pages_per_request
        assert (
            capacity <= stride
        ), f"decode batch {infer_state.batch_size} exceeds the page-index capacity {self.max_decode_rows}"
        flat = infer_state.attention_backend_manager.alloc_reused_bytes(nbytes=stride * torch.int32.itemsize)
        return flat.view(dtype=torch.int32)[:capacity]

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FP8FlashInferGQADecodeMetadata:
        """建这一步的 attention 状态，并 plan FlashInfer 的 decode wrapper。

        每一行单独 plan 成一个请求，投机 decode 的多行不用再分组。
        CUDA graph 步按 batch 大小各留一个 wrapper。另一个 microbatch 是另一个实例。
        replay 原地改写这个 wrapper 的缓冲，再用 fast_decode_plan 重新 plan，
        调度时把每个请求都当成这一步的最长长度。
        """
        # 另一个 microbatch 稍后在同一条 stream 上跑，所以复用这份 workspace。
        infer_state.attention_backend_manager.reset_scratch()
        workspace = infer_state.attention_backend_manager.alloc_scratch_bytes(nbytes=self.get_scratch_buffer_bytes())
        from lightllm.common.basemodel.infer_struct import GraphMode
        import flashinfer
        from flashinfer.decode import fast_decode_plan

        kv_indices = self._fixed_page_indices(infer_state)
        page_indptr, kv_last_page_len = flashinfer_page_metadata(
            infer_state=infer_state, page_size=self.infer_page_size, kv_indices=kv_indices
        )

        key = infer_state.batch_size
        captured = self._graph_wrappers.get(key) if infer_state.graph_mode is not GraphMode.EAGER else None
        if captured is not None:
            wrapper, captured_starts, captured_last_page_len = captured
            captured_starts.copy_(page_indptr)
            captured_last_page_len.copy_(kv_last_page_len)
            pages_per_request = triton.cdiv(infer_state.max_kv_seq_len, self.infer_page_size)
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
            return FP8FlashInferGQADecodeMetadata(wrapper=wrapper, infer_page_size=self.infer_page_size)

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
        return FP8FlashInferGQADecodeMetadata(wrapper=wrapper, infer_page_size=self.infer_page_size)

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FP8FlashInferGQADecodeMetadata,
        att_inputs: FP8KVAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状、dtype 和设备与 q 相同。

        q 和 out 是连续的 FP16 或 BF16，设备和 cache、att_metadata 相同。
        cache 槽按整页排，槽的 stride 可以带 padding，包括共享存储上切出来的 K、V。
        Q、K、V 只读，out 不能和它们或 attention 状态的缓冲重叠。
        scratch 就是 plan 好的 wrapper workspace，所以这里不调用 alloc_func。
        decode 每个 batch 行一条 query。
        """
        scales = att_inputs.kv_scales
        assert att_inputs.q.dtype == self.att_config.dtype, "q does not match the att_config"
        assert scales is not None, "kv_scales must be given exactly when the att_config has kv_quant"
        k, v = att_inputs.k_cache, att_inputs.v_cache
        k = k.view(-1, att_metadata.infer_page_size, k.shape[1], k.shape[2])
        v = v.view(-1, att_metadata.infer_page_size, v.shape[1], v.shape[2])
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
    def check_att_config_supported(cls, role: str, att_config: FP8KVAttConfig, build_info: AttentionBuildInfo) -> None:
        check_fp8_flashinfer_config(att_config=att_config)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: FP8KVAttConfig, build_info: AttentionBuildInfo) -> None:
        """用这份配置跑一行 query 的 FlashInfer decode。"""
        configure_flashinfer_jit_arch()
        import flashinfer

        page_size = 1
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        kv_dtype = torch.float8_e4m3fn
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
        wrapper.run(q=q, paged_kv_cache=(k, v), k_scale=1.0, v_scale=1.0, out=out)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
