import os
import pickle
from lightllm.server.core.objs.atomic_lock import AtomicShmLock
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import create_or_link_shm

LIGHTLLM_REQS_BUFFER_BYTE_SIZE = int(os.getenv("LIGHTLLM_REQS_BUFFER_BYTE_SIZE", 64 * 1024 * 1024))  # 默认64M buf

logger = init_logger(__name__)


class ShmObjsIOBuffer:
    def __init__(self, tail_str="", byte_size=None):
        self.args = get_env_start_args()
        self.byte_size = LIGHTLLM_REQS_BUFFER_BYTE_SIZE if byte_size is None else int(byte_size)
        self.name = f"ShmReqsBufferParams_{tail_str}"
        self.lock = AtomicShmLock(lock_name=f"ShmReqsBufferParams_atomlock_{tail_str}")
        self._create_or_link_shm()
        self.node_world_size = self.args.tp // self.args.nnodes

    def set_ready(self):
        with self.lock:
            assert self.int_view[0] == 0
            self.int_view[0] = self.node_world_size
        return

    def sub_state(self):
        with self.lock:
            cur_value = self.int_view[0]
            assert cur_value > 0
            self.int_view[0] = cur_value - 1
        return

    def is_empty(self):
        with self.lock:
            return self.int_view[0] == 0

    def is_ready(self):
        with self.lock:
            return self.int_view[0] == self.node_world_size

    def try_append_list(self, items) -> bool:
        """Atomically write or append list items while unclaimed by readers.

        State encoding in int_view[0]:
          0: empty
         -1: ready and unclaimed (safe for writer to append under self.lock)
         >0: claimed by rank 0 and being read by node_world_size ranks
        """
        if not items:
            return True
        with self.lock:
            state = self.int_view[0]
            if state > 0:
                return False
            if state == -1:
                bytes_len = self.int_view[1]
                existing = pickle.loads(self.shm.buf[8 : 8 + bytes_len])
                combined = existing + list(items)
            else:
                combined = list(items)
            obj_bytes = pickle.dumps(combined)
            if 8 + len(obj_bytes) > self.byte_size:
                if state == -1:
                    return False
                raise ValueError(f"ShmObjsIOBuffer {self.name} payload {len(obj_bytes)} exceeds {self.byte_size - 8}")
            self.int_view[1] = len(obj_bytes)
            self.shm.buf[8 : 8 + len(obj_bytes)] = obj_bytes
            self.int_view[0] = -1
            return True

    def claim_ready(self) -> bool:
        """Atomically claim an unclaimed (-1) batch for all local ranks to read."""
        with self.lock:
            if self.int_view[0] == -1:
                self.int_view[0] = self.node_world_size
                return True
            return self.int_view[0] == self.node_world_size

    def write_obj(self, obj):
        obj_bytes = pickle.dumps(obj)
        self.int_view[1] = len(obj_bytes)
        self.shm.buf[8 : 8 + len(obj_bytes)] = obj_bytes
        return

    def read_obj(self):
        bytes_len = self.int_view[1]
        obj = pickle.loads(self.shm.buf[8 : 8 + bytes_len])
        return obj

    def _create_or_link_shm(self):
        def _init_buffer(shm):
            # 前4个字节是特殊的计数用途，router写入后，被各个推理进程在拿去所有数据后，减1后归0
            shm.buf.cast("i")[0] = 0

        self.shm = create_or_link_shm(self.name, self.byte_size, init_fn=_init_buffer)
        self.int_view = self.shm.buf.cast("i")
        return
