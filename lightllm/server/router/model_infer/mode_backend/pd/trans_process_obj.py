import queue
import time
import threading
import psutil
import torch.multiprocessing as mp
from typing import Callable
from dataclasses import dataclass
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


@dataclass
class KVTransProcess:
    process: mp.Process = None
    task_in_queue: mp.Queue = None
    task_out_queue: mp.Queue = None
    device_id: int = None

    def start_process(
        self,
        device_id: int,
        manager,
        start_func: Callable,
    ) -> bool:
        from .base_kv_move_manager import BaseKVMoveManager

        manager: BaseKVMoveManager = manager
        self.device_id = device_id
        self.task_in_queue = mp.Queue()
        self.task_out_queue = mp.Queue()

        try:
            self.process = start_func(
                manager.args,
                device_id,
                self.task_in_queue,
                self.task_out_queue,
            )
            return self.process is not None
        except Exception as e:
            logger.warning(f"Failed start kv trans process for device {device_id}: {e}")
            logger.exception(str(e))
            return False

    def _wait_for_status(self, expected_status: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.error(
                    f"KV trans process for device {self.device_id} timed out waiting for {expected_status}"
                )
                return False
            try:
                status = self.task_out_queue.get(timeout=min(1.0, remaining))
            except queue.Empty:
                if self.process is None or not self.process.is_alive():
                    logger.error(
                        f"KV trans process for device {self.device_id} exited while waiting for {expected_status}"
                    )
                    return False
                continue

            if status != expected_status:
                logger.error(
                    f"KV trans process for device {self.device_id} expected {expected_status}, got {status}"
                )
                return False
            return True

    def wait_init(
        self,
        proc_start_timeout: float = 60.0,
        mem_managers_timeout: float = 60.0,
    ) -> bool:
        try:
            if not self._wait_for_status("proc_start", timeout=proc_start_timeout):
                return False
            if not self._wait_for_status("get_resources_ok", timeout=mem_managers_timeout):
                return False
            return True
        except Exception as e:
            logger.warning(f"Failed init kv trans process for device {self.device_id}: {e}")
            logger.exception(str(e))
            return False

    def init_all(
        self,
        device_id: int,
        manager,
        start_func: Callable,
    ):
        if not self.start_process(
            device_id=device_id,
            manager=manager,
            start_func=start_func,
        ):
            return False
        return self.wait_init()

    def is_trans_process_health(self):
        try:
            process = psutil.Process(self.process.pid)
            if not (process.is_running() and process.status() != psutil.STATUS_ZOMBIE):
                logger.error(f"kv trans process for device: {self.device_id} dead!!!")
                return False
            else:
                return True
        except:
            return False

    def wait_until_ready(self):
        for _ in range(600):
            try:
                status = self.task_out_queue.get(timeout=1)
            except queue.Empty:
                if not self.process.is_alive():
                    logger.error(f"KV trans process for device {self.device_id} exited during initialization")
                    return False
                continue

            if status != "module_ready":
                logger.error(f"KV trans module for device {self.device_id} failed to initialize: {status}")
                return False
            return True

        logger.error(f"KV trans module for device {self.device_id} initialization timed out")
        return False

    def killself(self):
        if self.process is not None and self.process.is_alive():
            try:
                self.process.kill()
            except ProcessLookupError:
                pass
