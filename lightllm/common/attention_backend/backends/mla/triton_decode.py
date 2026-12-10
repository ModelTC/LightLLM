"""Triton MLA decode。读 latent cache，按分段 schedule 计算。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lightllm.common.attention_backend.backend import (
    AttentionBuildInfo,
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from . import MLADecodeAttConfig, MLADecodeAttInputs, MLAPrefillAttConfig, MLAPrefillAttInputs

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo
    from lightllm.common.attention_backend.kernels.mla.decode.gqa_flash_decoding import (
        MLADecodeSchedule,
    )


@dataclass(frozen=True)
class TritonMLADecodeMetadata:
    """decode 这一步要读的物理槽和分段 schedule。"""

    # 请求编号到物理 token 槽的表。请求 i 读 req_to_token_indexs[b_req_idx[i], :b_seq_len[i]]。
    req_to_token_indexs: torch.Tensor
    # 这一步每个 decode 行对应的请求编号，形状 [batch]。
    b_req_idx: torch.Tensor
    # 每个请求已经写入的 kv 长度，形状 [batch]。
    b_seq_len: torch.Tensor
    # 按本配置的头数、latent、旋转维度和 dtype 做好的分段计划。
    schedule: "MLADecodeSchedule"


class TritonMLADecodeBackend(DecodeAttentionBackend[MLADecodeAttConfig, TritonMLADecodeMetadata, MLADecodeAttInputs]):
    # --- 构造函数 ---
    def __init__(
        self,
        role: str,
        microbatch_index: int,
        att_config: MLADecodeAttConfig,
        build_info: AttentionBuildInfo,
    ) -> None:
        super().__init__(
            role=role,
            microbatch_index=microbatch_index,
            att_config=att_config,
            build_info=build_info,
        )
        self.graph_max_kv_seq_len = build_info.graph_max_kv_seq_len
        self._graph_schedules: dict[int, "MLADecodeSchedule"] = {}

    # --- 功能函数 ---
    def create_att_metadata(self, infer_state: InferStateInfo) -> TritonMLADecodeMetadata:
        """按当前 b_seq_len 算分段 schedule，这一步的各层共用。

        CUDA graph 步按 batch 大小复用一份 schedule，并原地改写，让捕获的 kernel 读到回放长度的分段。
        kernel 配置按 graph 容量选取，捕获和回放一致；eager 步用平均长度。
        """
        from lightllm.common.attention_backend.kernels.mla.decode.gqa_flash_decoding import (
            plan_mla_decode_schedule,
            update_mla_decode_schedule,
        )
        from lightllm.common.basemodel.infer_struct import GraphMode

        key = infer_state.batch_size
        schedule = self._graph_schedules.get(key) if infer_state.graph_mode is not GraphMode.EAGER else None
        if schedule is not None:
            update_mla_decode_schedule(schedule, infer_state.b_seq_len)
        else:
            config = self.att_config
            if infer_state.graph_mode is not GraphMode.EAGER:
                kv_seq_len_bound = self.graph_max_kv_seq_len
                assert (
                    kv_seq_len_bound is not None
                ), f"a {infer_state.graph_mode.value} step needs the CUDA graph kv length capacity"
                tuning_seq_len = kv_seq_len_bound
            else:
                tuning_seq_len = infer_state.total_token_num // infer_state.batch_size
            schedule = plan_mla_decode_schedule(
                b_seq_len=infer_state.b_seq_len,
                q_head_num=config.num_heads,
                kv_lora_rank=config.kv_lora_rank,
                q_rope_dim=config.qk_rope_head_dim,
                dtype=config.dtype,
                tuning_seq_len=tuning_seq_len,
            )
            if infer_state.graph_mode is not GraphMode.EAGER:
                self._graph_schedules[key] = schedule

        return TritonMLADecodeMetadata(
            req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
            b_req_idx=infer_state.b_req_idx,
            b_seq_len=infer_state.b_seq_len,
            schedule=schedule,
        )

    def forward(
        self,
        infer_state: InferStateInfo,
        att_metadata: TritonMLADecodeMetadata,
        att_inputs: MLADecodeAttInputs,
        out: torch.Tensor,
        alloc_func=torch.empty,
    ) -> torch.Tensor:
        """把结果写入 out 并返回。out 与 q_nope 的形状 [requests, num_heads, kv_lora_rank]、dtype、device 相同。

        输入和 cache 只读。out 的最后一维步长为 1，并且不能和它们重叠。
        """
        from lightllm.common.attention_backend.kernels.mla.decode.gqa_flash_decoding import (
            gqa_token_decode_attention_flash_decoding,
        )

        config = self.att_config
        q_nope, q_rope, kv, rank = (
            att_inputs.q_nope,
            att_inputs.q_rope,
            att_inputs.kv_cache,
            config.kv_lora_rank,
        )
        assert q_nope.shape[1:] == (config.num_heads, rank) and q_nope.dtype == config.dtype
        assert q_rope.shape[-1] == config.qk_rope_head_dim
        assert kv.shape[-1] == rank + config.qk_rope_head_dim
        gqa_token_decode_attention_flash_decoding(
            q_nope=q_nope,
            q_rope=q_rope,
            kv_nope=kv[:, :, :rank],
            kv_rope=kv[:, :, rank:],
            req_to_token_indexs=att_metadata.req_to_token_indexs,
            b_req_idx=att_metadata.b_req_idx,
            b_seq_len=att_metadata.b_seq_len,
            softmax_scale=config.softmax_scale,
            schedule=att_metadata.schedule,
            out=out,
            alloc_tensor_func=alloc_func,
        )
        return out

    # --- 配置检查 ---
    @classmethod
    def check_att_config_supported(
        cls, role: str, att_config: MLADecodeAttConfig, build_info: AttentionBuildInfo
    ) -> None:
        # 每一行 query 只读自己请求的前缀，一个请求的多行之间是因果的。
        if not att_config.causal:
            raise NotImplementedError("Triton MLA decode supports only causal attention")
