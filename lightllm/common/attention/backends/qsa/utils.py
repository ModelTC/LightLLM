"""QSA 两套实现共用的选页 batch。FA3 计算分别在 qsa_noquant 和 qsa_fp8kv 里。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from lightllm.common.basemodel.infer_struct import InferStateInfo


@dataclass
class QSABatch:
    """一步里所有 QSA 层共用的选页信息。名字与 infer state、FA3 metadata 对齐。"""

    # 请求到 token 槽的表，即 req_manager.req_to_token_indexs。
    req_to_token_indexs: torch.Tensor
    # 每个 packed 行对应的请求号。HOLD 行是 -1。
    active_req_idx: torch.Tensor
    # 每个请求已经写入的 kv 长度。
    active_kv_seq_len: torch.Tensor
    # 每个 query 属于哪个请求。
    q_req_idx: torch.Tensor
    # 每个 query 能看到的 kv 长度。
    q_kv_seq_len: torch.Tensor
    # FA3 读的每个 query 的 cache 长度，含还没凑满一组的尾巴。
    b_att_seq_len: torch.Tensor
    # 这一步新写入的物理槽，即 infer_state.mem_index。
    mem_index: torch.Tensor
    # 这一步 query 的 RoPE。
    position_cos: torch.Tensor
    position_sin: torch.Tensor
    # query token 的 int32 累积起点，形状 [batch + 1]。
    b1_cu_q_seq_len: torch.Tensor

    @classmethod
    def from_metadata(
        cls,
        metadata,
        req_to_token_indexs,
        mem_index,
        position_cos,
        position_sin,
        compress_ratio: int,
        token_budget: int,
    ):
        q_kv_seq_len = metadata.visible_lengths
        # indexer 的预算按完整组计算。query 还要看到还没凑满一组的尾巴。
        tail = q_kv_seq_len % compress_ratio
        b_att_seq_len = (q_kv_seq_len - tail).clamp_max(token_budget) + tail
        return cls(
            req_to_token_indexs=req_to_token_indexs,
            active_req_idx=metadata.active_rows,
            active_kv_seq_len=metadata.key_lengths,
            q_req_idx=metadata.query_rows,
            q_kv_seq_len=q_kv_seq_len,
            b_att_seq_len=b_att_seq_len,
            mem_index=mem_index,
            position_cos=position_cos,
            position_sin=position_sin,
            b1_cu_q_seq_len=metadata.b1_cu_q_seq_len,
        )


def build_qsa_batch(infer_state, *, compress_ratio: int, token_budget: int) -> QSABatch:
    """用这一步已经准备好的 packed metadata 和 RoPE 初始化 QSABatch。"""
    from lightllm.models.qwen4_moe.triton_kernel.input_metadata import combine_mrope

    config = infer_state.qwen4_moe_config
    position_cos, position_sin = combine_mrope(
        infer_state.position_cos,
        infer_state.position_sin,
        config["rope_scaling"]["mrope_section"],
    )
    return QSABatch.from_metadata(
        metadata=infer_state.qwen4_moe_metadata,
        req_to_token_indexs=infer_state.req_manager.req_to_token_indexs,
        mem_index=infer_state.mem_index,
        position_cos=position_cos,
        position_sin=position_sin,
        compress_ratio=compress_ratio,
        token_budget=token_budget,
    )


def qsa_batch_from_infer_state(infer_state: InferStateInfo) -> QSABatch | None:
    """取这一步已经建好的 QSABatch。还没有、但 packed metadata 已经在时，用模型配置补建一份。"""
    batch = getattr(infer_state, "qsa_batch", None)
    if batch is not None or getattr(infer_state, "qwen4_moe_metadata", None) is None:
        return batch
    config = infer_state.qwen4_moe_config
    batch = build_qsa_batch(
        infer_state=infer_state,
        compress_ratio=config["indexer_compress_ratio"],
        token_budget=config["indexer_budget"],
    )
    infer_state.qsa_batch = batch
    return batch


def publish_qsa_batch(infer_state, batch: QSABatch) -> None:
    """把这一步的 QSABatch 放到 infer state 和已经创建的 metadata 上。"""
    from .qsa_fp8kv.fa3_decode import FP8FA3QSADecodeMetadata
    from .qsa_fp8kv.fa3_prefill import FP8FA3QSAPrefillMetadata
    from .qsa_noquant.fa3_decode import FA3QSADecodeMetadata
    from .qsa_noquant.fa3_prefill import FA3QSAPrefillMetadata

    infer_state.qsa_batch = batch
    att_metadata = getattr(infer_state, "att_metadata", None)
    if not att_metadata:
        return
    for metadata in att_metadata.values():
        if isinstance(
            metadata,
            (FA3QSAPrefillMetadata, FA3QSADecodeMetadata, FP8FA3QSAPrefillMetadata, FP8FA3QSADecodeMetadata),
        ):
            metadata.batch = batch
