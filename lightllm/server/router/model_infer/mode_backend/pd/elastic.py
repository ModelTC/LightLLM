"""A single-node DP group with resident weights and two independent NIXL transports."""
import os

from lightllm.server.router.model_infer.infer_batch import g_infer_context
from lightllm.server.router.model_infer.mode_backend.dp_backend.impl import DPChunkedPrefillBackend
from lightllm.utils.envs_utils import get_env_start_args
from .decode_node_impl.decode_impl_for_dp import PDDPForDecodeNode as Decode
from .prefill_node_impl.prefill_impl_for_dp import PDDPChunkedForPrefillNode as Prefill


class ElasticDPBackend(Prefill, Decode):
    def __init__(self, queues):
        DPChunkedPrefillBackend.__init__(self)
        self.queues = queues
        self.support_overlap = False

    def init_model(self, kvargs):
        # Build both compute paths, including the DSpark draft and decode graph.
        get_env_start_args().run_mode = "normal"
        super().init_model(kvargs)

    def init_custom(self):
        self.delta_exporter = None
        if os.getenv("LIGHTLLM_CLUSTER_L2_DECODE_DELTA") == "1":
            from lightllm.common.kv_cache.decode_delta import DecodeDelta

            self.delta_exporter = DecodeDelta(self.host_prefix_l2)
        self.role_epoch = -1
        self.switch_role("prefill", 0)

    def switch_role(self, mode, epoch):
        if epoch <= self.role_epoch:
            return
        if self.role_epoch >= 0 and g_infer_context.requests_mapping:
            raise RuntimeError("PD role change while requests still own KV")
        if mode not in self.queues:
            raise ValueError("Unknown PD role")
        self.args.run_mode = self.run_mode = mode
        self.info_queue = self.queues[mode]
        self.is_pd_decode_mode = mode == "decode"
        self.classed_req_no_decode = self.classed_req_strict_prefill = not self.is_pd_decode_mode
        if self.is_pd_decode_mode:
            self.pd_prefill_chunked_handle_func = None
            self.decode_delta = self.delta_exporter
            Decode.init_custom(self)
        else:
            self.pd_prefill_chunked_handle_func = self._prefill_chuncked_handle_func
            self.decode_delta = None
            Prefill.init_custom(self)
        self.role_epoch = epoch
        self.logger.info("Activated PD role %s epoch %s", mode, epoch)

    def _init_reqs(self, reqs):
        if self.is_pd_decode_mode:
            return Decode._init_reqs(self, reqs)
        return DPChunkedPrefillBackend._init_reqs(self, reqs)

    def _filter_not_ready_reqs(self, req_ids):
        return (Decode if self.is_pd_decode_mode else Prefill)._filter_not_ready_reqs(self, req_ids)

    def _create_pd_trans_task(self, *args, **kwargs):
        return (Decode if self.is_pd_decode_mode else Prefill)._create_pd_trans_task(self, *args, **kwargs)
