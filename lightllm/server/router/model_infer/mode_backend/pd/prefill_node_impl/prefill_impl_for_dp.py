import torch.multiprocessing as mp
from typing import List, Tuple, Union
from numpy import ndarray
from lightllm.server.router.model_infer.infer_batch import InferReq
from lightllm.utils.log_utils import init_logger
from .prefill_impl import PDChunkedPrefillForPrefillNode, PDChunckedTransTask
from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend

logger = init_logger(__name__)


class PDDPChunkedForPrefillNode(DPChunkedPrefillBackend):
    def __init__(self, info_queue: mp.Queue) -> None:
        super().__init__()
        self.support_overlap = False
        self.info_queue: mp.Queue = info_queue
        self.classed_req_no_decode = True
        self.pd_prefill_chunked_handle_func = self._prefill_chuncked_handle_func

    def init_custom(self):
        PDChunkedPrefillForPrefillNode.init_custom(self)
        return

    _before_pd_prefill = PDChunkedPrefillForPrefillNode._before_pd_prefill
    _notify_pd_allocation_ready = PDChunkedPrefillForPrefillNode._notify_pd_allocation_ready
    _pd_bind_ready = PDChunkedPrefillForPrefillNode._pd_bind_ready
    _consume_pd_bind = PDChunkedPrefillForPrefillNode._consume_pd_bind
    _bind_pd_decode_node = PDChunkedPrefillForPrefillNode._bind_pd_decode_node
    _submit_ready_pages = PDChunkedPrefillForPrefillNode._submit_ready_pages

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        return PDChunkedPrefillForPrefillNode._filter_not_ready_reqs(self, req_ids)

    def _prefill_chuncked_handle_func(
        self, req_obj: InferReq, next_token_id: int, next_token_prob: float, output_len: int
    ):
        return PDChunkedPrefillForPrefillNode._prefill_chuncked_handle_func(
            self, req_obj=req_obj, next_token_id=next_token_id, next_token_prob=next_token_prob, output_len=output_len
        )

    def _create_pd_trans_task(
        self,
        req_obj: InferReq,
        mem_indexes: Union[List[int], ndarray],
        kv_start_index: int,
        kv_end_index: int,
        page_kind: str = "kv",
    ) -> PDChunckedTransTask:
        return PDChunkedPrefillForPrefillNode._create_pd_trans_task(
            self,
            req_obj=req_obj,
            mem_indexes=mem_indexes,
            kv_start_index=kv_start_index,
            kv_end_index=kv_end_index,
            page_kind=page_kind,
        )
