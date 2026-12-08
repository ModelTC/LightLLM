"""FA3 GQA prefill。KV cache 按模型 dtype 存。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch
import triton

from lightllm.common.attention.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import GQAAttConfig, GQAAttInputs
from .utils import check_fa3_gqa_config, check_fa3_gqa_inputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class FA3GQAPrefillMetadata:
    """Prefill 的页表。请求 i 占 page_table 的第 i 行。"""

    # page_table[i, j] 是请求 i 上第 j 页的物理页号，覆盖 token [j * page_size, (j + 1) * page_size)。
    page_table: torch.Tensor
    # 每个请求已经写入的 kv 长度，形状 [batch]。
    b_att_seq_len: torch.Tensor
    # query token 的 int32 累积起点，形状 [batch + 1]。
    b1_cu_q_seq_len: torch.Tensor
    # 新写入 kv 的 int32 累积起点，形状 [batch + 1]。
    b1_cu_kv_seq_len: torch.Tensor
    # 这一步最长的 query。
    max_q_seq_len: int
    # kernel 读 cache 用的页大小。外部分配页是 backend.page_size。
    infer_page_size: int
    # 每个 query token 的 image span 右端，不含该位置。文本 token 为 0。
    b_image_token_end: Optional[torch.Tensor] = None


class FA3GQAPrefillBackend(PrefillAttentionBackend[GQAAttConfig, FA3GQAPrefillMetadata, GQAAttInputs]):
    """任意 scale、因果或非因果、单侧或双侧滑窗、以及 sink 都可以。"""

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
        if att_config.bidirectional_image_spans:
            from lightllm.utils.neo_fa3_utils import HAS_NEO_FA3, NEO_FA3_INSTALL_HINT

            if not HAS_NEO_FA3:
                raise NotImplementedError(
                    "FA3 bidirectional image spans need FA3 with image_token_end support.\n" + NEO_FA3_INSTALL_HINT
                )
        self.page_size = build_info.page_size
        raw = os.getenv("LIGHTLLM_INFER_PAGE_SIZE")
        self.infer_page_size = int(raw) if raw else self.page_size
        assert self.page_size % self.infer_page_size == 0, (
            "infer_page_size must divide page_size, "
            f"got page_size={self.page_size}, infer_page_size={self.infer_page_size}"
        )

    # --- 属性 ---

    @property
    def requires_cpu_cache_sync(self) -> bool:
        # 设为 1 / TRUE / ON 时，FA3 与 CPU cache 搬运在 GPU 上互相等待。
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> FA3GQAPrefillMetadata:
        """为这一步的请求现建一份页表。"""
        from lightllm.common.basemodel.triton_kernel.fa3_utils import page_table_copy

        page_table = torch.empty(
            (
                infer_state.batch_size,
                triton.cdiv(infer_state.max_kv_seq_len, self.infer_page_size),
            ),
            dtype=torch.int32,
            device=infer_state.b_seq_len.device,
        )
        page_table_copy(
            page_table=page_table,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            page_size=self.infer_page_size,
        )
        return FA3GQAPrefillMetadata(
            page_table=page_table,
            b_att_seq_len=infer_state.b_seq_len,
            b1_cu_q_seq_len=infer_state.b1_cu_q_seq_len.int(),
            b1_cu_kv_seq_len=infer_state.b1_cu_kv_seq_len.int(),
            max_q_seq_len=infer_state.max_q_seq_len,
            infer_page_size=self.infer_page_size,
            b_image_token_end=getattr(infer_state, "b_image_token_end", None),
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: FA3GQAPrefillMetadata,
        att_inputs: GQAAttInputs,
        *,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入并返回 out，形状、dtype 和设备与 q 相同。

        cache 槽按整页排，当前 query 的 KV 已经在 cache 里。Q、K、V 只读，out 不能和它们重叠。FA3 自己管 scratch，所以这里不调用 alloc_func。
        """
        config = self.att_config
        check_fa3_gqa_inputs(att_config=config, att_inputs=att_inputs)
        paged_cache = dict(
            q=att_inputs.q,
            k_cache=att_inputs.k_cache.view(
                -1, att_metadata.infer_page_size, att_inputs.k_cache.shape[1], att_inputs.k_cache.shape[2]
            ),
            v_cache=att_inputs.v_cache.view(
                -1, att_metadata.infer_page_size, att_inputs.v_cache.shape[1], att_inputs.v_cache.shape[2]
            ),
            page_table=att_metadata.page_table,
            cache_seqlens=att_metadata.b_att_seq_len,
            cu_seqlens_q=att_metadata.b1_cu_q_seq_len,
            cu_seqlens_k_new=att_metadata.b1_cu_kv_seq_len,
            max_seqlen_q=att_metadata.max_q_seq_len,
            softmax_scale=config.softmax_scale,
            causal=config.causal,
            softcap=0.0,
            return_softmax_lse=False,
        )
        if config.bidirectional_image_spans:
            from lightllm.utils.neo_fa3_utils import flash_attn_with_kvcache_neo

            assert att_metadata.b_image_token_end is not None, "bidirectional image spans need b_image_token_end"
            # Neo FA3 自己返回输出，再拷进 out。
            result = flash_attn_with_kvcache_neo(
                **paged_cache,
                window_size=(-1, -1),
                k_descale=None,
                v_descale=None,
                image_token_end=att_metadata.b_image_token_end,
            )
            out.copy_(result)
        else:
            from lightllm.utils.sgl_utils import flash_attn_with_kvcache

            flash_attn_with_kvcache(
                **paged_cache,
                window_size=config.sliding_window,
                sinks=att_inputs.sink_logits,
                out=out,
            )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        check_fa3_gqa_config(att_config=att_config)

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config: GQAAttConfig, build_info: AttentionBuildInfo) -> None:
        """用这份配置跑一个请求的 FA3 prefill。"""
        page_size = build_info.page_size
        heads, kv_heads, dim = (
            att_config.num_heads,
            att_config.num_kv_heads,
            att_config.head_dim,
        )
        q = torch.randn(page_size, heads, dim, dtype=att_config.dtype, device="cuda")
        cache_shape = (page_size, kv_heads, dim)
        k_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
        v_cache = torch.randn(cache_shape, dtype=att_config.dtype, device="cuda")
        page_table = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
        cache_seqlens = torch.tensor([page_size], dtype=torch.int32, device="cuda")
        cu = torch.tensor([0, page_size], dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        sinks = torch.zeros(heads, dtype=att_config.dtype, device="cuda") if att_config.has_sinks else None
        if att_config.bidirectional_image_spans:
            from lightllm.utils.neo_fa3_utils import flash_attn_with_kvcache_neo

            result = flash_attn_with_kvcache_neo(
                q=q,
                k_cache=k_cache.view(-1, page_size, k_cache.shape[1], k_cache.shape[2]),
                v_cache=v_cache.view(-1, page_size, v_cache.shape[1], v_cache.shape[2]),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu,
                cu_seqlens_k_new=cu,
                max_seqlen_q=page_size,
                softmax_scale=att_config.softmax_scale,
                causal=att_config.causal,
                window_size=(-1, -1),
                softcap=0.0,
                return_softmax_lse=False,
                k_descale=None,
                v_descale=None,
                image_token_end=torch.full((page_size,), page_size, dtype=torch.int32, device="cuda"),
            )
            out.copy_(result)
        else:
            from lightllm.utils.sgl_utils import flash_attn_with_kvcache

            flash_attn_with_kvcache(
                q=q,
                k_cache=k_cache.view(-1, page_size, k_cache.shape[1], k_cache.shape[2]),
                v_cache=v_cache.view(-1, page_size, v_cache.shape[1], v_cache.shape[2]),
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu,
                cu_seqlens_k_new=cu,
                max_seqlen_q=page_size,
                softmax_scale=att_config.softmax_scale,
                causal=att_config.causal,
                window_size=att_config.sliding_window,
                softcap=0.0,
                return_softmax_lse=False,
                sinks=sinks,
                out=out,
            )
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise RuntimeError(f"{cls.__name__} runtime check produced a non-finite output")
