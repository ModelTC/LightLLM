from lightllm.server import ttft_probe as probe
import uvloop
import asyncio

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
import zmq
import os
import inspect
import pickle
import time
import threading
import concurrent.futures
import setproctitle
from queue import Empty, Queue
from typing import List
from lightllm.server.core.objs import ShmReqManager, Req, StartArgs
from lightllm.server.core.objs.io_objs import GroupReqIndexes
from lightllm.utils.graceful_utils import graceful_registry
from .cpu_cache_client import CpuKvCacheClient
from lightllm.utils.log_utils import init_logger
from lightllm.utils.process_check import start_parent_check_thread
from lightllm.utils.envs_utils import get_unique_server_name
from lightllm.utils.shm_port_args import get_shm_port_args

logger = init_logger(__name__)


class MultiLevelKVCacheManager:
    def __init__(
        self,
        args: StartArgs,
        instance_disk_cache_dir,
    ):
        self.args: StartArgs = args
        ports = get_shm_port_args()
        context = zmq.Context(2)
        self.zmq_recv_socket = context.socket(zmq.PULL)
        self.zmq_recv_socket.bind(f"{args.zmq_mode}127.0.0.1:{ports.multi_level_kv_cache_port}")

        self.send_to_router = context.socket(zmq.PUSH)
        self.send_to_router.connect(f"{args.zmq_mode}127.0.0.1:{ports.router_port}")
        logger.info(f"send_to_router sendhwm {self.send_to_router.getsockopt(zmq.SNDHWM)}")
        self.cpu_cache_client = CpuKvCacheClient(only_create_meta_data=False, init_shm_data=True)
        self.cluster_l2 = None
        if os.getenv("LIGHTLLM_CLUSTER_L2_NODES") and args.run_mode == "prefill":
            from .cluster_l2 import CpuClusterL2

            self.cluster_l2 = CpuClusterL2.from_env(args, self.cpu_cache_client)
            logger.info("Cluster L2 peers in probe order %s", self.cluster_l2.peers)
        self.shm_req_manager = ShmReqManager()
        self.only_cpu_cache_enable = args.enable_cpu_cache and not args.enable_disk_cache
        # 磁盘io在NVMe SSD上需要大量并发才能发挥性能
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=6 if self.only_cpu_cache_enable else 500)
        # 控制进行 cpu cache 页面匹配的时间，超过时间则不再匹配，直接转发。
        self.cpu_cache_time_out = 0.5
        self.recv_queue = Queue(maxsize=1024)
        # ZeroMQ sockets are not thread-safe. Cache workers enqueue completed
        # requests so the recv_loop thread remains the sole socket owner.
        self.send_to_router_queue = Queue()
        self.finished_req_fd = os.eventfd(0, os.EFD_CLOEXEC | os.EFD_NONBLOCK)
        self.cpu_cache_thread = threading.Thread(target=self.cpu_cache_hanle_loop, daemon=True)
        self.cpu_cache_thread.start()

        self.disk_cache_worker = None
        self.disk_cache_thread = None
        if self.args.enable_disk_cache:
            from .disk_cache_worker import DiskCacheWorker

            self.disk_cache_worker = DiskCacheWorker(
                disk_cache_storage_size=self.args.disk_cache_storage_size,
                cpu_cache_client=self.cpu_cache_client,
                cache_dir=instance_disk_cache_dir,
            )
            self.disk_cache_thread = threading.Thread(target=self.disk_cache_worker.run, daemon=True)
            self.disk_cache_thread.start()
        return

    def cpu_cache_hanle_loop(self):
        while True:
            try:
                current_group_req = self.recv_queue.get()

                self.executor.submit(self._handle_group_req_multi_cache_match, current_group_req, time.time())
            except BaseException as e:
                logger.exception(str(e))

    def _cpu_cache_match(self, token_hash_list: List[int]) -> List[int]:
        """
        匹配 CPU cache，返回持有引用且数据已就绪的最长前缀。
        Returns:
            all_pages: 命中的page索引列表,len(all_pages)即为命中长度
        """
        all_pages = []
        self.cpu_cache_client.lock.acquire_sleep1ms()
        for token_hash in token_hash_list:
            page_index, _ = self.cpu_cache_client.query_one_page(token_hash)
            if page_index is None:
                break
            all_pages.append(page_index)
        self.cpu_cache_client.lock.release()
        return all_pages

    def _disk_cache_match(self, token_hash_list: List[int], all_pages: List[int]) -> tuple[List[int], int]:
        """
        加载缺失的磁盘缓存页，返回持有引用且数据已就绪的最长前缀。
        Returns:
            (finded_page_indexes, disk_page_num): 最终匹配到的页面索引列表(最长前缀)和从disk加载的页面数量
        """
        cpu_hit_len = len(all_pages)
        loadable_len = self.disk_cache_worker.query_loadable_pages(hashs=token_hash_list, start_pos=cpu_hit_len)
        if loadable_len == 0:
            return all_pages, 0

        missing_hash_keys = token_hash_list[cpu_hit_len : cpu_hit_len + loadable_len]
        self.cpu_cache_client.lock.acquire_sleep1ms()
        allocated_pages, _ = self.cpu_cache_client.allocate_pages(
            hash_keys=missing_hash_keys, disk_offload_enable=self.args.enable_disk_cache
        )
        self.cpu_cache_client.lock.release()

        # 收集成功分配的页面,直接append到all_pages
        new_page_indexes = []
        for page_index in allocated_pages:
            if page_index == -1:
                break
            all_pages.append(page_index)
            new_page_indexes.append(page_index)

        if not new_page_indexes:
            return all_pages, 0

        # 计算需要从disk加载的范围,必须按block边界对齐
        block_size = self.disk_cache_worker.service._n
        start_block = cpu_hit_len // block_size
        load_start_pos = start_block * block_size

        hashs = token_hash_list[: cpu_hit_len + len(new_page_indexes)]
        if not self.disk_cache_worker.load_pages(hashs=hashs, page_indexes=all_pages, start_pos=load_start_pos):
            self.cpu_cache_client.lock.acquire_sleep1ms()
            self.cpu_cache_client.recycle_pages(new_page_indexes)
            self.cpu_cache_client.lock.release()
            return all_pages[:cpu_hit_len], 0

        self.cpu_cache_client.lock.acquire_sleep1ms()
        self.cpu_cache_client.update_pages_status_to_ready(
            page_list=all_pages,
            deref=False,
            disk_offload_enable=False,
        )
        self.cpu_cache_client.lock.release()
        return all_pages, len(new_page_indexes)

    def _handle_group_req_multi_cache_match(self, group_req_indexes: GroupReqIndexes, start_time: float):
        """
        match cpu cache and disk cache pages
        """
        # 超时时，放弃进行 cache page 的匹配。
        current_time = time.time()
        if current_time - start_time >= self.cpu_cache_time_out:
            if getattr(self, "cluster_l2", None):
                self.cluster_l2.record_entry_timeout()
            self._queue_finished_group_req(group_req_indexes)
            logger.warning(
                f"cache matching time out {current_time - start_time}s, "
                f"group_req_id: {group_req_indexes.group_req_id}"
            )
            return

        reqs_shm_index = group_req_indexes.shm_req_indexes
        reqs = [self.shm_req_manager.get_req_obj_by_index(index) for index in reqs_shm_index]

        # 对每个请求进行cpu cache page 的匹配操作。
        for req in reqs:
            # diverse_mode 只有主请求一个初始化 cpu cache 信息。
            if self.args.diverse_mode and req.request_id != req.group_req_id:
                continue

            if req.is_aborted:
                continue

            req: Req = req
            if req.sample_params.prompt_logprobs >= 0:
                continue

            probe.mark(req.request_id, "cpu_start")
            token_hash_list = req.token_hash_list.get_all()
            if len(token_hash_list) == 0:
                continue

            finded_page_indexes: List[int] = []
            req.disk_prompt_cache_len = 0

            # 匹配 CPU cache
            all_pages = self._cpu_cache_match(token_hash_list)
            if len(all_pages) == len(token_hash_list) or self.only_cpu_cache_enable:
                finded_page_indexes = all_pages
            else:
                # 匹配 disk cache并load到cpu cache
                finded_page_indexes, disk_page_num = self._disk_cache_match(token_hash_list, all_pages)

                try:
                    token_hash_page_len_list = req.token_hash_page_len_list.get_all()

                    if disk_page_num == 0 or len(finded_page_indexes) == 0:
                        req.disk_prompt_cache_len = 0
                    else:
                        all_page_num = len(finded_page_indexes)
                        cpu_match_page_num = all_page_num - disk_page_num

                        if cpu_match_page_num == 0:
                            cpu_match_page_len = 0
                        else:
                            cpu_match_page_len = token_hash_page_len_list[cpu_match_page_num - 1]

                        req.disk_prompt_cache_len = token_hash_page_len_list[all_page_num - 1] - cpu_match_page_len
                except Exception as e:
                    # 因为不清楚上面的代码是否存在边界 bug，调用者是多线程的，自己打日志记录，避免
                    # 日志无法记录， 无法排查问题。
                    logger.exception(f"calculate disk prompt cache len has exception {str(e)}")
                    raise e

            cluster = getattr(self, "cluster_l2", None)
            probe.mark(req.request_id, "local_end")
            if (
                cluster
                and not req.is_aborted
                and cluster.track_text(
                    group_req_indexes.multimodal_params, token_hash_list, req.token_hash_page_len_list.get_all()
                )
                and len(finded_page_indexes) < len(token_hash_list)
            ):
                remaining = self.cpu_cache_time_out - (time.time() - start_time)
                probe.mark(req.request_id, "cluster_start")
                cluster.extend(
                    token_hash_list,
                    req.token_hash_page_len_list.get_all(),
                    finded_page_indexes,
                    budget=min(0.1, remaining),
                    hint=getattr(group_req_indexes.multimodal_params, "cluster_l2_hint", None),
                )
            req.cpu_cache_match_page_indexes.fill(finded_page_indexes)
            probe.mark(req.request_id, "cpu_end", len(finded_page_indexes))

        for req in reqs:
            self.shm_req_manager.put_back_req_obj(req)

        self._queue_finished_group_req(group_req_indexes)
        return

    def _queue_finished_group_req(self, group_req_indexes: GroupReqIndexes):
        self.send_to_router_queue.put(group_req_indexes)
        os.eventfd_write(self.finished_req_fd, 1)

    def _send_finished_group_reqs(self):
        while True:
            try:
                group_req_indexes = self.send_to_router_queue.get_nowait()
            except Empty:
                return
            self.send_to_router.send_pyobj(group_req_indexes, protocol=pickle.HIGHEST_PROTOCOL)

    def recv_loop(self):
        poller = zmq.Poller()
        poller.register(self.zmq_recv_socket, zmq.POLLIN)
        poller.register(self.finished_req_fd, zmq.POLLIN)
        try:
            recv_max_count = 128

            while True:
                ready = dict(poller.poll())
                if self.finished_req_fd in ready:
                    os.eventfd_read(self.finished_req_fd)
                    self._send_finished_group_reqs()
                if self.zmq_recv_socket not in ready:
                    continue

                recv_objs = []
                try:
                    # 一次最多从 zmq 中取 recv_max_count 个请求，防止 zmq 队列中请求数量过多导致阻塞了主循环。
                    for _ in range(recv_max_count):
                        recv_obj: GroupReqIndexes = self.zmq_recv_socket.recv_pyobj(zmq.NOBLOCK)
                        assert isinstance(recv_obj, GroupReqIndexes)
                        recv_objs.append(recv_obj)

                        start_time = recv_obj.time_mark
                        logger.info(
                            f"multi_level_kv_cache recive group req id {recv_obj.group_req_id} "
                            f"cost time {time.time() - start_time} s"
                        )

                    # 当队列中存在较多的请求时，将一次接受的数量上调
                    recv_max_count = min(int(recv_max_count * 1.3), 256)
                except zmq.Again:
                    # 当队列已经开始清空的时候，将一次接受的数量下调
                    recv_max_count = 128

                for recv_obj in recv_objs:
                    self.recv_queue.put(recv_obj)

        except Exception as e:
            logger.exception(f"detoken process has exception {str(e)}")
        return


def start_multi_level_kv_cache_manager(args, instance_disk_cache_dir, pipe_writer):
    # 注册graceful 退出的处理
    graceful_registry(inspect.currentframe().f_code.co_name)
    setproctitle.setproctitle(f"lightllm::{get_unique_server_name()}::multi_level_kv_cache")
    start_parent_check_thread()

    try:
        manager = MultiLevelKVCacheManager(
            args=args,
            instance_disk_cache_dir=instance_disk_cache_dir,
        )
    except Exception as e:
        logger.exception(f"start multi_level_kv_cache_manager has exception {str(e)}")
        pipe_writer.send(str(e))
        raise

    pipe_writer.send("init ok")
    try:
        manager.recv_loop()
    finally:
        if manager.cluster_l2:
            manager.cluster_l2.close()
    return
