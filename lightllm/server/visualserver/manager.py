import zmq
import zmq.asyncio
import asyncio
import uvloop
import rpyc
import socket
import pickle
import inspect
import setproctitle
import threading
import collections
from typing import List
from lightllm.server.core.objs.io_objs.group_req import GroupReqIndexes
from lightllm.server.core.objs import ShmReqManager, StartArgs

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
from lightllm.server.multimodal_params import MultimodalParams, ImageItem
from .model_infer import start_model_process, VisualModelRpcClient
from lightllm.common.basemodel.attention_vit.create_utils import init_vit_att_backend
from lightllm.utils.log_utils import init_logger
from lightllm.utils.graceful_utils import graceful_registry
from lightllm.utils.process_check import start_parent_check_thread
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.shm_port_args import get_shm_port_args
from rpyc.utils.classic import obtain


logger = init_logger(__name__)


class _ImageCompletionEvent(threading.Event):
    """Completion event carrying failure state, with exposed_* hooks for hardened RPyC netrefs."""

    def __init__(self) -> None:
        super().__init__()
        self.failed = False
        self.error_msg: Optional[str] = None

    def set_failed(self, error_msg: str = "") -> None:
        self.failed = True
        self.error_msg = error_msg or "Visual inference worker failed"
        self.set()

    def exposed_set(self) -> None:
        self.set()

    def exposed_set_failed(self, error_msg: str = "") -> None:
        self.set_failed(error_msg)


class VisualManager:
    def __init__(
        self,
        args: StartArgs,
    ):
        self.args = args
        ports = get_shm_port_args()
        context = zmq.Context(2)
        enable_audio = not args.disable_audio
        if enable_audio:
            self.send_to_next_module = context.socket(zmq.PUSH)
            self.send_to_next_module.connect(f"{args.zmq_mode}127.0.0.1:{ports.audio_port}")
        else:
            if args.enable_cpu_cache:
                self.send_to_next_module = context.socket(zmq.PUSH)
                self.send_to_next_module.connect(f"{args.zmq_mode}127.0.0.1:{ports.multi_level_kv_cache_port}")
            else:
                self.send_to_next_module = context.socket(zmq.PUSH)
                self.send_to_next_module.connect(f"{args.zmq_mode}127.0.0.1:{ports.router_port}")

        self.zmq_recv_socket = context.socket(zmq.PULL)
        self.zmq_recv_socket.bind(f"{args.zmq_mode}127.0.0.1:{ports.visual_port}")
        self.cache_client = rpyc.connect("localhost", ports.cache_port, config={"allow_pickle": True})
        self.cache_client._channel.stream.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.model_weightdir = args.model_dir
        self.vit_dp = args.visual_dp
        self.vit_tp = args.visual_tp
        # image 最大推理 batch size
        self.infer_batch_size = args.visual_infer_batch_size
        self.send_batch_size = args.visual_send_batch_size
        self.shm_req_manager = ShmReqManager()
        self.lock = asyncio.Lock()

    async def wait_to_model_ready(self):

        self.model_rpcs: List[List[VisualModelRpcClient]] = [[] for _ in range(self.vit_dp)]
        self.vit_attn_backend = init_vit_att_backend(index=0)
        rpc_models = await asyncio.gather(*(start_model_process() for _ in range(self.vit_dp * self.vit_tp)))
        for dp_rank_id in range(self.vit_dp):
            start_idx = dp_rank_id * self.vit_tp
            self.model_rpcs[dp_rank_id].extend(rpc_models[start_idx : start_idx + self.vit_tp])

        init_model_ret = []
        ports = get_shm_port_args()
        visual_nccl_ports = ports.visual_nccl_ports
        for dp_rank_id in range(self.vit_dp):  # async init model process
            for tp_rank_id in range(self.vit_tp):
                device_id = self.args.visual_gpu_ids[dp_rank_id * self.vit_tp + tp_rank_id]
                kvargs = {
                    "weight_dir": self.model_weightdir,
                    "device_id": device_id,
                    "vit_tp": self.vit_tp,
                    "cache_port": ports.cache_port,
                    "tp_rank_id": tp_rank_id,
                    "dp_rank_id": dp_rank_id,
                    "data_type": self.args.data_type,
                    "visual_nccl_port": visual_nccl_ports[dp_rank_id],
                    "quant_type": self.args.vit_quant_type,
                    "quant_cfg": self.args.vit_quant_cfg,
                    "max_batch_size": max(self.infer_batch_size // self.vit_dp, 1),
                    "vit_attn_backend": self.vit_attn_backend,
                }
                init_model_ret.append(self.model_rpcs[dp_rank_id][tp_rank_id].init_model(kvargs))
        await asyncio.gather(*init_model_ret)
        return

    def get_need_infer_images(self, group_req_indexes: GroupReqIndexes) -> List[ImageItem]:
        shm_req = self.shm_req_manager.get_req_obj_by_index(group_req_indexes.shm_req_indexes[0])
        is_aborted = shm_req.is_aborted
        disable_prompt_cache = shm_req.sample_params.disable_prompt_cache
        self.shm_req_manager.put_back_req_obj(shm_req)
        # case 0
        if is_aborted:
            # 因为连接断开 aborted 掉的请求也需要传输到后续的模块进行处理
            # 因为采用 shm 来映射所有的 req 对象以后，引用管理情况复杂了
            # 需要一些一致的流程来保证不出现异步问题。
            return []

        multimodal_params = group_req_indexes.multimodal_params
        img_uuids = [img.uuid for img in multimodal_params.images]
        # disable prompt cache通常用来测试，需要也去掉image cache的影响
        if disable_prompt_cache:
            ready_image = [False] * len(img_uuids)
        else:
            if len(img_uuids) > 0:
                ready_image = obtain(self.cache_client.root.get_items_embed(img_uuids))
            else:
                ready_image = []

        images_need_infer = []
        for img, ready in zip(multimodal_params.images, ready_image):
            if not ready:
                images_need_infer.append(img)

        return images_need_infer

    async def handle_group_indexes(self, group_req_indexes: GroupReqIndexes):
        images_need_infer = self.get_need_infer_images(group_req_indexes)

        if len(images_need_infer) > 0:
            try:
                await self.handle_images(images_need_infer)
                if not all(obtain(self.cache_client.root.get_items_embed([img.uuid for img in images_need_infer]))):
                    raise RuntimeError("Visual inference worker failed to populate image embeddings")
            except Exception as e:
                logger.exception(str(e))
                for shm_req_index in group_req_indexes.shm_req_indexes:
                    shm_req = self.shm_req_manager.get_req_obj_by_index(shm_req_index)
                    shm_req.is_aborted = True
                    self.shm_req_manager.put_back_req_obj(shm_req)
        self.send_to_next_module.send_pyobj(group_req_indexes, protocol=pickle.HIGHEST_PROTOCOL)
        return

    async def handle_images(self, images_need_infer: List[ImageItem]):
        if not hasattr(self, "cur_dp_index"):
            self.cur_dp_index = 0

        dp_to_handle_images = collections.defaultdict(list)
        for image in images_need_infer:
            self.cur_dp_index += 1
            select_dp = self.cur_dp_index % self.vit_dp
            dp_to_handle_images[select_dp].append((image, _ImageCompletionEvent()))

        submitted_dps = []
        taskes = []
        for dp_index in range(self.vit_dp):
            _images = dp_to_handle_images[dp_index]
            if _images:
                submitted_dps.append(dp_index)
                taskes.append(
                    self.infer_images(dp_index, images=[e[0] for e in _images], events=[e[1] for e in _images])
                )

        async with self.lock:
            results = await asyncio.gather(*taskes, return_exceptions=True)

        first_submit_exc = None
        accepted_dps = []
        for dp_index, res in zip(submitted_dps, results):
            if isinstance(res, BaseException):
                logger.exception(str(res))
                if first_submit_exc is None:
                    first_submit_exc = res
            else:
                accepted_dps.append(dp_index)

        # Wait for every submitted image event on every DP worker that accepted its batch before
        # propagating any submission error or returning, so cache refs are never released while
        # an accepted worker is still writing embeddings.
        first_worker_error = None
        for dp_index in accepted_dps:
            for _, event in dp_to_handle_images[dp_index]:
                await asyncio.to_thread(event.wait)
                if getattr(event, "failed", False) and first_worker_error is None:
                    first_worker_error = getattr(event, "error_msg", None) or "Visual inference worker failed"

        if first_submit_exc is not None:
            raise first_submit_exc
        if first_worker_error is not None:
            raise RuntimeError(first_worker_error)
        return

    async def infer_images(self, dp_index: int, images, events):
        taskes = []
        for vit_tp_rank in range(self.vit_tp):
            task = self.model_rpcs[dp_index][vit_tp_rank].run_task(images, events)
            taskes.append(task)
        await asyncio.gather(*taskes)

    async def loop_for_netio_req(self):
        try:
            while True:
                recv_req: GroupReqIndexes = await asyncio.to_thread(self.zmq_recv_socket.recv_pyobj)
                if isinstance(recv_req, GroupReqIndexes):
                    asyncio.create_task(self.handle_group_indexes(group_req_indexes=recv_req))
                else:
                    assert False, f"Error Req Inf {recv_req}"
        except Exception as e:
            logger.exception(str(e))

    def clean_up(self):
        return


def start_visual_process(args, pipe_writer):
    import lightllm.utils.rpyc_fix_utils as _

    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::visual_server")
    start_parent_check_thread()
    try:
        visualserver = VisualManager(args=args)
        asyncio.run(visualserver.wait_to_model_ready())
        from lightllm.utils.gc_utils import configure_process_gc

        configure_process_gc(process_label="visual_server")
    except Exception as e:
        logger.exception(str(e))
        visualserver.clean_up()
        raise e

    pipe_writer.send("init ok")

    def handle_exception(loop, context):
        logger.exception(f"VisualServer Caught exception: {str(context)}")

    loop = asyncio.new_event_loop()
    loop.set_exception_handler(handle_exception)
    asyncio.set_event_loop(loop)
    loop.run_until_complete(visualserver.loop_for_netio_req())
    return
