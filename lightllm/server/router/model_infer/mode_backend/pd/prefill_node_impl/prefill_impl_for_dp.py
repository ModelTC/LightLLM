import os
import torch.multiprocessing as mp
from typing import List, Tuple
from lightllm.server.router.model_infer.infer_batch import InferReq
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from .prefill_impl import PDChunkedPrefillForPrefillNode, PDChunckedTransTask
from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend

logger = init_logger(__name__)

PREFILL_ENABLE_OVERLAP_ENV = "LIGHTLLM_PREFILL_ENABLE_OVERLAP"


def _is_prefill_overlap_enabled() -> bool:
    raw = os.getenv(PREFILL_ENABLE_OVERLAP_ENV)
    if raw is None or raw.strip() == "":
        return False
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{PREFILL_ENABLE_OVERLAP_ENV} must be boolean (0/1/true/false), got {raw!r}")


class PDDPChunkedForPrefillNode(DPChunkedPrefillBackend):
    def __init__(self, info_queue: mp.Queue) -> None:
        super().__init__()
        self.support_overlap = bool(get_env_start_args().enable_prefill_overlap or _is_prefill_overlap_enabled())
        if self.support_overlap:
            logger.info("Enabled PD Prefill CPU-GPU overlap")
        self.info_queue: mp.Queue = info_queue
        self.classed_req_no_decode = True
        self.pd_prefill_chunked_handle_func = self._prefill_chuncked_handle_func

    def init_custom(self):
        PDChunkedPrefillForPrefillNode.init_custom(self)
        return

    def _mark_prefill_transfer_failed(self, req_obj: InferReq) -> None:
        return PDChunkedPrefillForPrefillNode._mark_prefill_transfer_failed(self, req_obj)

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        return PDChunkedPrefillForPrefillNode._filter_not_ready_reqs(self, req_ids)

    def _prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ):
        return PDChunkedPrefillForPrefillNode._prefill_chuncked_handle_func(
            self, req_obj=req_obj, next_token_id=next_token_id, next_token_prob=next_token_prob, output_len=output_len
        )

    def _normal_prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ) -> None:
        return PDChunkedPrefillForPrefillNode._normal_prefill_chuncked_handle_func(
            self,
            req_obj=req_obj,
            next_token_id=next_token_id,
            next_token_prob=next_token_prob,
            output_len=output_len,
        )

    def _pf_prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ) -> None:
        return PDChunkedPrefillForPrefillNode._pf_prefill_chuncked_handle_func(
            self,
            req_obj=req_obj,
            next_token_id=next_token_id,
            next_token_prob=next_token_prob,
            output_len=output_len,
        )

    def _prefill_first_decode_kv_is_ready(self, req_obj: InferReq) -> bool:
        return PDChunkedPrefillForPrefillNode._prefill_first_decode_kv_is_ready(self, req_obj=req_obj)

    def _on_pf_decode_kv_ready(self, req_id: int) -> None:
        return PDChunkedPrefillForPrefillNode._on_pf_decode_kv_ready(self, req_id=req_id)

    def _create_pd_trans_task(
        self, req_obj: InferReq, kv_start_index: int, kv_end_index: int, page_kind: str = "kv"
    ) -> PDChunckedTransTask:
        return PDChunkedPrefillForPrefillNode._create_pd_trans_task(
            self,
            req_obj=req_obj,
            kv_start_index=kv_start_index,
            kv_end_index=kv_end_index,
            page_kind=page_kind,
        )
