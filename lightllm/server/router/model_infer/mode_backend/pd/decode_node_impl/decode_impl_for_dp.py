import numpy as np
import torch.multiprocessing as mp
from lightllm.server.router.model_infer.infer_batch import g_infer_context, InferReq
from lightllm.utils.log_utils import init_logger
from typing import List, Tuple
from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend
from .decode_impl import PDDecodeNode, PDChunckedTransTaskGroup

logger = init_logger(__name__)


class PDDPForDecodeNode(DPChunkedPrefillBackend):
    def __init__(self, info_queue: mp.Queue) -> None:
        super().__init__()
        self.info_queue: mp.Queue = info_queue
        self.classed_req_strict_prefill = False
        return

    def init_custom(self):
        return PDDecodeNode.init_custom(self)

    def _init_reqs(self, reqs: List[Tuple]):
        return PDDecodeNode._init_reqs(self, reqs=reqs)

    def _init_pd_receive_tasks(self, req_obj: InferReq):
        return PDDecodeNode._init_pd_receive_tasks(self, req_obj=req_obj)

    def _filter_not_ready_reqs(self, req_ids: List[int]) -> List[InferReq]:
        return PDDecodeNode._filter_not_ready_reqs(self, req_ids=req_ids)

    def _normal_decode_node_gen_trans_tasks(self, req_obj: InferReq):
        return PDDecodeNode._normal_decode_node_gen_trans_tasks(self, req_obj=req_obj)

    def _pf_decode_node_gen_trans_tasks(self, req_obj: InferReq) -> None:
        return PDDecodeNode._pf_decode_node_gen_trans_tasks(self, req_obj=req_obj)

    def _create_pd_trans_task(
        self,
        req_obj: InferReq,
        mem_indexes: np.ndarray,
        kv_start_index: int,
        kv_end_index: int,
        group: PDChunckedTransTaskGroup,
        page_kind: str = "kv",
    ):
        return PDDecodeNode._create_pd_trans_task(
            self,
            req_obj=req_obj,
            mem_indexes=mem_indexes,
            kv_start_index=kv_start_index,
            kv_end_index=kv_end_index,
            group=group,
            page_kind=page_kind,
        )
