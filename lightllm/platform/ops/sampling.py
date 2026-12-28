from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from lightllm.common.req_manager.req_sampling_params import ReqSamplingParamsManager
    from lightllm.server.router.model_infer.infer_batch import InferReq


class ApplyPenalty(Protocol):
    def __call__(
        self,
        Logits: torch.Tensor,
        b_req_idx: torch.Tensor,
        b_length_penalty_param: torch.Tensor,
        b_mask_eos_reqs: torch.Tensor,
        p_token_ids: torch.Tensor,
        p_token_counts: torch.Tensor,
        p_cumsum_seq_len: torch.Tensor,
        eos_ids: torch.Tensor,
        sampling_params_manager: "ReqSamplingParamsManager",
    ) -> None:
        ...


class ApplyPenaltyGpuCache(Protocol):
    def __call__(
        self,
        Logits: torch.Tensor,
        b_req_idx: torch.Tensor,
        b_length_penalty_param: torch.Tensor,
        b_mask_eos_reqs: torch.Tensor,
        eos_ids: torch.Tensor,
        sampling_params_manager: "ReqSamplingParamsManager",
    ) -> None:
        ...


class ApplyInvalidTokenIds(Protocol):
    def __call__(
        self,
        Logits: torch.Tensor,
        invalid_token_ids: torch.Tensor,
        cu_invalid_token_num: torch.Tensor,
    ) -> None:
        ...


class TokenIdCounter(Protocol):
    def __call__(
        self,
        prompt_ids: torch.Tensor,
        out_token_id_counter: torch.Tensor,
    ) -> None:
        ...


class UpdateReqToTokenIdCounter(Protocol):
    def __call__(
        self,
        b_req_idx: torch.Tensor,
        next_token_ids: torch.Tensor,
        req_to_out_token_id_counter: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> None:
        ...


class TopPTopKSample(Protocol):
    def __call__(
        self,
        reqs: list["InferReq"],
        probs: torch.Tensor,
        b_top_ps: torch.Tensor,
        b_top_ks: torch.Tensor,
        exist_req_use_random_seed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ...


@dataclass(frozen=True)
class SamplingOps:
    # 基于压缩历史 token 计数的频率/存在/重复惩罚原地算子，作用于采样前 Logits
    apply_penalty: ApplyPenalty
    # 基于 GPU 侧 token 计数缓存的惩罚原地算子，作用于采样前 Logits
    apply_penalty_gpu_cache: ApplyPenaltyGpuCache
    # 将非法/禁用 token ID 对应 logit 屏蔽的原地算子，用于约束采样或词表过滤
    apply_invalid_token_ids: ApplyInvalidTokenIds
    # 统计单条请求 prompt 中各 token 出现次数的计数算子，写入 out_token_id_counter
    token_id_counter: TokenIdCounter
    # 每步解码后原地递增请求级输出 token 计数表的算子，支持可选 mask 过滤无效槽位
    update_req_to_token_id_counter: UpdateReqToTokenIdCounter
    # 基于概率分布执行 Top-P / Top-K 随机采样的算子，返回采样概率与对应 token ID
    top_p_top_k_sample: TopPTopKSample
