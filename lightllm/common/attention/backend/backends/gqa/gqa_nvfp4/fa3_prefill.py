"""FA3 NVFP4 GQA prefill：按需临时反量化，超限自动回退 Triton kernel。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention.backend.backend import AttentionBuildInfo, PrefillAttentionBackend
from . import NVFP4AttConfig
from ..gqa_noquant import GQAAttInputs
from .triton_prefill import NVFP4TritonPrefillMetadata
from .utils import require_nvfp4_device

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass(frozen=True)
class NVFP4FA3PrefillMetadata:
    """FA3 NVFP4 prefill 步级元数据，各层共享。"""

    # 每请求的请求池编号，反量化时查对应的物理槽位。
    b_req_idx: torch.Tensor
    # 裁剪时用原序列长度计算物理表偏移，未裁剪则直接按累计长度读取。
    original_lengths: torch.Tensor | None
    # 请求编号和逻辑位置到 KV 物理槽位的映射表。
    req_to_token_indexs: torch.Tensor
    # 单请求本步最大查询行数，供 FA3 规划。
    max_q_seq_len: int
    # 查询行的累积偏移，包含末尾总长度。
    cu_q: torch.Tensor
    # 可见 KV 后缀的累积偏移，解码和 FA3 共用。
    cu_kv: torch.Tensor
    # 裁剪后每请求 KV 行数上界，限制解码网格。
    max_kv_len: int
    # 本步暂存 K 和 V 各自需要的总行数上界。
    total_kv_tokens: int
    # 请求长度悬殊时的紧凑块到请求映射，各层共享。普通批次直接用矩形网格。
    tile_requests: torch.Tensor | None


class NVFP4FA3PrefillBackend(
    PrefillAttentionBackend[NVFP4AttConfig, NVFP4FA3PrefillMetadata | NVFP4TritonPrefillMetadata, GQAAttInputs]
):
    """直接继承 PrefillAttentionBackend 的 Hopper FA3 NVFP4 prefill 实现。"""

    max_dequant_workspace_bytes = 256 * 1024 * 1024

    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        require_nvfp4_device()
        if torch.cuda.get_device_capability() != (9, 0):
            raise NotImplementedError("NVFP4 FA3 prefill requires Hopper")
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        from lightllm.common.attention.backend.kernels.gqa.nvfp4.prefill import (
            context_attention_nvfp4,
            plan_nvfp4_prefill,
        )

        self._plan_triton_prefill = plan_nvfp4_prefill
        self._triton_prefill = context_attention_nvfp4

    # --- 属性 ---
    @property
    def requires_cpu_cache_sync(self) -> bool:
        from lightllm.utils.envs_utils import enable_env_vars

        return enable_env_vars("LIGHTLLM_FA3_CPU_CACHE_SYNC")

    # --- 每步 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> NVFP4FA3PrefillMetadata | NVFP4TritonPrefillMetadata:
        config = self.att_config
        total = infer_state.total_token_num
        max_kv_len = infer_state.max_kv_seq_len
        left = config.sliding_window[0]
        # The earliest query starts at ready. Dropping an invisible prefix
        # shifts both FA3's bottom-right alignment and the key positions equally.
        trim = left >= 0 and infer_state.max_cache_len > left
        if trim:
            max_kv_len = min(max_kv_len, left + infer_state.max_q_seq_len)
            # At least one request drops max_cache_len - left tokens.
            total = min(
                total - (infer_state.max_cache_len - left),
                infer_state.input_ids.numel() + infer_state.b_req_idx.numel() * left,
            )
        workspace_bytes = 2 * total * config.num_kv_heads * config.head_dim * config.dtype.itemsize
        # The dequantizer uses one grid.y position per request. Decide once for all layers in this step.
        if workspace_bytes > self.max_dequant_workspace_bytes or infer_state.b_req_idx.numel() > 65535:
            plan = self._plan_triton_prefill(
                batch=infer_state.b_req_idx.numel(),
                heads=config.num_heads,
                dim=config.head_dim,
                max_q_len=infer_state.max_q_seq_len,
                max_kv_len=infer_state.max_kv_seq_len,
                sliding_window=config.sliding_window,
            )
            return NVFP4TritonPrefillMetadata(
                b_req_idx=infer_state.b_req_idx,
                b_q_start_loc=infer_state.b_q_start_loc,
                b_seq_len=infer_state.b_seq_len,
                b_ready_cache_len=infer_state.b_ready_cache_len,
                req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
                plan=plan,
            )
        cu_kv = infer_state.b1_cu_kv_seq_len.int()
        if trim:
            lengths = infer_state.b_seq_len - (infer_state.b_ready_cache_len - left).clamp_min(0)
            cu_kv = torch.empty_like(cu_kv)
            cu_kv[:1].zero_()
            torch.cumsum(input=lengths, dim=0, dtype=torch.int32, out=cu_kv[1:])
        from lightllm.common.basemodel.triton_kernel.kv_copy.dequantize_nvfp4 import plan_dequant_tiles

        return NVFP4FA3PrefillMetadata(
            tile_requests=plan_dequant_tiles(cu_seqlens=cu_kv, total=total, max_length=max_kv_len),
            b_req_idx=infer_state.b_req_idx,
            original_lengths=infer_state.b_seq_len if trim else None,
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            max_q_seq_len=infer_state.max_q_seq_len,
            cu_q=infer_state.b1_cu_q_seq_len.int(),
            cu_kv=cu_kv,
            max_kv_len=max_kv_len,
            total_kv_tokens=total,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: NVFP4FA3PrefillMetadata | NVFP4TritonPrefillMetadata,
        att_inputs: GQAAttInputs,
        out: torch.Tensor,
        alloc_func: Callable = torch.empty,
    ) -> torch.Tensor:
        if isinstance(att_metadata, NVFP4TritonPrefillMetadata):
            self._triton_prefill(
                q=att_inputs.q,
                k=att_inputs.k_cache,
                v=att_inputs.v_cache,
                out=out,
                req=att_metadata.b_req_idx,
                starts=att_metadata.b_q_start_loc,
                lengths=att_metadata.b_seq_len,
                ready=att_metadata.b_ready_cache_len,
                table=att_metadata.req_to_token_indexs,
                plan=att_metadata.plan,
                alloc_func=alloc_func,
                causal=self.att_config.causal,
                sliding_window=self.att_config.sliding_window,
            )
            return out

        from lightllm.common.basemodel.triton_kernel.kv_copy.dequantize_nvfp4 import dequantize_nvfp4_kv
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        config = self.att_config
        q, k, v = att_inputs.q, att_inputs.k_cache, att_inputs.v_cache
        shape = (att_metadata.total_kv_tokens, config.num_kv_heads, config.head_dim)
        kd = alloc_func(shape, dtype=q.dtype, device=q.device)
        vd = alloc_func(shape, dtype=q.dtype, device=q.device)
        dequantize_nvfp4_kv(
            k=k,
            v=v,
            table=att_metadata.req_to_token_indexs,
            requests=att_metadata.b_req_idx,
            lengths=att_metadata.original_lengths,
            cu_seqlens=att_metadata.cu_kv,
            max_length=att_metadata.max_kv_len,
            tile_requests=att_metadata.tile_requests,
            k_out=kd,
            v_out=vd,
        )
        flash_attn_varlen_func(
            q=q,
            k=kd,
            v=vd,
            cu_seqlens_q=att_metadata.cu_q,
            cu_seqlens_k=att_metadata.cu_kv,
            max_seqlen_q=att_metadata.max_q_seq_len,
            max_seqlen_k=att_metadata.max_kv_len,
            causal=config.causal,
            window_size=config.sliding_window,
            out=out,
        )
        return out

    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(
        cls,
        role: str,
        att_config: NVFP4AttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        from lightllm.utils.sgl_utils import flash_attn_varlen_func

        if flash_attn_varlen_func is None:
            raise NotImplementedError("NVFP4 FA3 prefill requires the SGL varlen attention kernel")
        from sgl_kernel.flash_attn import is_fa3_supported

        if not is_fa3_supported():
            raise NotImplementedError("SGL FA3 varlen attention is unavailable on this GPU")
        q = torch.zeros(1, att_config.num_heads, att_config.head_dim, dtype=att_config.dtype, device="cuda")
        kv = torch.zeros(1, att_config.num_kv_heads, att_config.head_dim, dtype=att_config.dtype, device="cuda")
        starts = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        out = flash_attn_varlen_func(
            q=q,
            k=kv,
            v=kv,
            cu_seqlens_q=starts,
            cu_seqlens_k=starts,
            max_seqlen_q=1,
            max_seqlen_k=1,
            causal=att_config.causal,
            window_size=att_config.sliding_window,
        )
        if not torch.isfinite(out).all():
            raise RuntimeError("NVFP4 FA3 prefill runtime check returned a non-finite value")
