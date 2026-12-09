import uvloop
import asyncio
import setproctitle

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import zmq
import inspect
from lightllm.server.core.objs import ShmReqManager, StartArgs
from lightllm.server.core.objs.io_objs import GroupReqIndexes
from lightllm.utils.graceful_utils import graceful_registry
from typing import Union, Dict, List
from .decode import decode_token
from .decode_req import DecodeReq
from ..tokenizer import get_tokenizer
import pickle
import time
from lightllm.utils.log_utils import init_logger
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.shm_port_args import get_shm_port_args

logger = init_logger(__name__)


class DeTokenizationManager:
    def __init__(
        self,
        args: StartArgs,
    ):
        self.args = args
        ports = get_shm_port_args()
        context = zmq.Context(2)
        self.zmq_recv_socket = context.socket(zmq.PULL)
        self.zmq_recv_socket.bind(f"{args.zmq_mode}127.0.0.1:{ports.detokenization_port}")

        self.pub_to_httpserver = context.socket(zmq.PUB)
        self.pub_to_httpserver.bind(f"{args.zmq_mode}127.0.0.1:{ports.http_server_port}")
        logger.info(f"pub_to_httpserver sendhwm {self.pub_to_httpserver.getsockopt(zmq.SNDHWM)}")
        self.tokenizer = get_tokenizer(args.model_dir, args.tokenizer_mode, trust_remote_code=args.trust_remote_code)
        self.all_special_ids = set(self.tokenizer.all_special_ids)
        self.req_id_to_out: Dict[int, DecodeReq] = {}
        self.eos_id = args.eos_id
        self.shm_req_manager = ShmReqManager()

    def _add_new_group_req_index(self, recv_obj: GroupReqIndexes):
        for req_index in recv_obj.shm_req_indexes:
            req = self.shm_req_manager.get_req_obj_by_index(req_index)
            req.link_prompt_ids_shm_array()
            req.link_logprobs_shm_array()

            decode_req = DecodeReq(req)
            self.req_id_to_out[req.request_id] = decode_req
        return

    def handle_loop(self):
        try:
            recv_max_count = 128
            while True:
                admit_start = time.perf_counter()
                admitted_count = 0
                try:
                    # 一次最多从 zmq 中取 recv_max_count 个请求，防止 zmq 队列中请求数量过多导致阻塞了主循环。
                    for _ in range(recv_max_count):
                        recv_obj: GroupReqIndexes = self.zmq_recv_socket.recv_pyobj(zmq.NOBLOCK)
                        assert isinstance(recv_obj, GroupReqIndexes)
                        self._add_new_group_req_index(recv_obj=recv_obj)
                        admitted_count += len(recv_obj.shm_req_indexes)

                    # 当队列中存在较多的请求时，将一次接受的数量上调
                    recv_max_count = min(int(recv_max_count * 1.3), 256)
                except zmq.ZMQError:
                    # 当队列已经开始清空的时候，将一次接受的数量下调
                    recv_max_count = 128
                admit_ms = (time.perf_counter() - admit_start) * 1000.0

                start_time = time.perf_counter()
                exist_need_detoken = self.gen_token_out()
                cost_time = (time.perf_counter() - start_time) * 1000.0
                if cost_time > 50 or admit_ms > 50:
                    logger.info(
                        f"detokenize batch cost time {cost_time:.2f} ms "
                        f"(admit_ms={admit_ms:.2f}, admitted={admitted_count}, "
                        f"decode_ms={getattr(self, '_last_decode_ms', 0.0):.2f}, "
                        f"release_ms={getattr(self, '_last_release_ms', 0.0):.2f}, "
                        f"active_reqs={len(self.req_id_to_out)}, "
                        f"queue_depth={getattr(self, '_last_queue_depth', 0)}, "
                        f"decoded_tokens={getattr(self, '_last_decoded_tokens', 0)})"
                    )

                if not exist_need_detoken:
                    time.sleep(0.002)

        except Exception as e:
            logger.exception(f"detoken process has exception {str(e)}")
        return

    def gen_token_out(self):
        exist_need_detoken = False
        exist_decode = False
        max_stop_seq_wakeups = 1
        max_tokens_per_req = 16
        decode_start = time.perf_counter()
        total_decoded_tokens = 0
        queue_depth = 0
        ready_group_req_ids = set()
        stop_seq_group_wakeups: Dict[int, int] = {}
        for decode_req in self.req_id_to_out.values():
            decoded_count = 0
            if decode_req.need_detoken():
                queue_depth += 1
            while decode_req.need_detoken() and not decode_req.out_queue_is_full():
                new_token_id, src_index = decode_req.get_next_token_id_and_index()
                decode_req.output_ids.append(new_token_id)
                special = new_token_id in self.all_special_ids
                count_output_tokens = len(decode_req.output_ids)

                exist_decode = True
                new_text = decode_token(
                    self.tokenizer,
                    decode_req,
                    int(new_token_id),
                    self.eos_id,
                )

                decode_req.req.out_tokens_queue.push(new_text, src_index, special, count_output_tokens)
                decoded_count += 1
                total_decoded_tokens += 1
                if decoded_count >= max_tokens_per_req:
                    break

            if decoded_count > 0:
                group_req_id = int(decode_req.req.group_req_id)
                ready_group_req_ids.add(group_req_id)
                if decoded_count > 1:
                    stop_seqs = getattr(decode_req.req.sample_params, "stop_sequences", None)
                    if getattr(stop_seqs, "size", 0) > 0:
                        prev_wakeups = stop_seq_group_wakeups.get(group_req_id, 1)
                        if decoded_count > prev_wakeups:
                            stop_seq_group_wakeups[group_req_id] = decoded_count
                        max_stop_seq_wakeups = max(max_stop_seq_wakeups, decoded_count)

            if decode_req.need_detoken():
                if not decode_req.out_queue_is_full():
                    exist_need_detoken = True

        # 通知 httpserver 进程：仅携带本批产生新 token 的 group_req_id，避免 O(N) 全表扫描。
        if exist_decode:
            self.pub_to_httpserver.send_pyobj(tuple(ready_group_req_ids), protocol=pickle.HIGHEST_PROTOCOL)
            for step in range(2, max_stop_seq_wakeups + 1):
                followup_ids = tuple(gid for gid, count in stop_seq_group_wakeups.items() if count >= step)
                if followup_ids:
                    self.pub_to_httpserver.send_pyobj(followup_ids, protocol=pickle.HIGHEST_PROTOCOL)
        self._last_decode_ms = (time.perf_counter() - decode_start) * 1000.0
        self._last_decoded_tokens = total_decoded_tokens
        self._last_queue_depth = queue_depth

        release_start = time.perf_counter()
        self.remove_finished_reqs()
        self._last_release_ms = (time.perf_counter() - release_start) * 1000.0

        return exist_need_detoken

    def remove_finished_reqs(self):
        finished_reqs: List[DecodeReq] = []
        for decode_req in self.req_id_to_out.values():
            if decode_req.can_set_release_mark():
                finished_reqs.append(decode_req)

        for decode_req in finished_reqs:
            decode_req.req.can_released_mark = True
            self.shm_req_manager.put_back_req_obj(decode_req.req)
            self.req_id_to_out.pop(decode_req.request_id, None)
        return


def start_detokenization_process(args, pipe_writer):
    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::detokenization_server")

    try:
        manager = DeTokenizationManager(
            args=args,
        )
    except Exception as e:
        pipe_writer.send(str(e))
        raise
    from lightllm.utils.gc_utils import configure_process_gc

    configure_process_gc(process_label="detokenization")
    pipe_writer.send("init ok")
    manager.handle_loop()
    return
