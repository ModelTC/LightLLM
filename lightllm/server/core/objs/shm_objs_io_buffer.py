import os
import pickle
import struct
from lightllm.server.core.objs.atomic_lock import AtomicShmLock
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import create_or_link_shm

LIGHTLLM_REQS_BUFFER_BYTE_SIZE = int(os.getenv("LIGHTLLM_REQS_BUFFER_BYTE_SIZE", 64 * 1024 * 1024))  # 默认64M buf

# Shared header layout (3 x int32 = 12 bytes):
#   int_view[0]: state (0=empty, -1=unclaimed framed batch, >0=remaining local rank readers)
#   int_view[1]: committed payload byte length starting at offset _HEADER_SIZE
#   int_view[2]: payload format mode (0=single pickled object, 1=append-only length-prefixed frames)
_HEADER_SIZE = 12
_FRAME_LEN_STRUCT = struct.Struct("<I")
_MODE_SINGLE_PICKLE = 0
_MODE_FRAMED_LIST = 1

logger = init_logger(__name__)


class ShmObjsIOBuffer:
    def __init__(self, tail_str="", byte_size=None):
        self.args = get_env_start_args()
        self.byte_size = LIGHTLLM_REQS_BUFFER_BYTE_SIZE if byte_size is None else int(byte_size)
        if self.byte_size < _HEADER_SIZE:
            raise ValueError(f"ShmObjsIOBuffer byte_size {self.byte_size} must be >= {_HEADER_SIZE}")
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
            next_value = cur_value - 1
            if next_value == 0:
                self.int_view[1] = 0
                self.int_view[2] = _MODE_SINGLE_PICKLE
            self.int_view[0] = next_value
        return

    def is_empty(self):
        with self.lock:
            return self.int_view[0] == 0

    def is_ready(self):
        with self.lock:
            return self.int_view[0] == self.node_world_size

    def try_append_list(self, items) -> bool:
        """Atomically write or append length-prefixed pickled frames while unclaimed by readers.

        Pickling happens completely outside ``self.lock`` so writers only copy the new frame
        at the tail offset under the spinlock instead of unpickling and re-pickling the queue.

        State encoding in int_view[0]:
          0: empty
         -1: ready and unclaimed (safe for writer to append under self.lock)
         >0: claimed by rank 0 and being read by node_world_size ranks
        """
        if not items:
            return True
        payload = pickle.dumps(list(items), protocol=pickle.HIGHEST_PROTOCOL)
        frame = _FRAME_LEN_STRUCT.pack(len(payload)) + payload
        frame_len = len(frame)
        with self.lock:
            state = self.int_view[0]
            if state > 0:
                return False
            if state == -1:
                if self.int_view[2] != _MODE_FRAMED_LIST:
                    return False
                cur_len = self.int_view[1]
            else:
                cur_len = 0
            if _HEADER_SIZE + cur_len + frame_len > self.byte_size:
                if state == -1:
                    return False
                raise ValueError(
                    f"ShmObjsIOBuffer {self.name} payload {frame_len} exceeds {self.byte_size - _HEADER_SIZE}"
                )
            start = _HEADER_SIZE + cur_len
            self.shm.buf[start : start + frame_len] = frame
            self.int_view[1] = cur_len + frame_len
            self.int_view[2] = _MODE_FRAMED_LIST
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
        obj_bytes = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        if _HEADER_SIZE + len(obj_bytes) > self.byte_size:
            raise ValueError(
                f"ShmObjsIOBuffer {self.name} payload {len(obj_bytes)} exceeds {self.byte_size - _HEADER_SIZE}"
            )
        self.int_view[1] = len(obj_bytes)
        self.int_view[2] = _MODE_SINGLE_PICKLE
        self.shm.buf[_HEADER_SIZE : _HEADER_SIZE + len(obj_bytes)] = obj_bytes
        return

    def read_obj(self):
        bytes_len = self.int_view[1]
        mode = self.int_view[2]
        if bytes_len < 0 or _HEADER_SIZE + bytes_len > self.byte_size:
            raise ValueError(
                f"Corrupt ShmObjsIOBuffer {self.name}: bytes_len={bytes_len}, capacity={self.byte_size - _HEADER_SIZE}"
            )
        if mode == _MODE_FRAMED_LIST:
            result = []
            buf = self.shm.buf
            pos = _HEADER_SIZE
            end = _HEADER_SIZE + bytes_len
            while pos < end:
                if pos + _FRAME_LEN_STRUCT.size > end:
                    raise ValueError(f"Corrupt framed ShmObjsIOBuffer {self.name}: truncated frame header")
                (frame_len,) = _FRAME_LEN_STRUCT.unpack_from(buf, pos)
                pos += _FRAME_LEN_STRUCT.size
                if pos + frame_len > end:
                    raise ValueError(f"Corrupt framed ShmObjsIOBuffer {self.name}: truncated frame payload")
                result.extend(pickle.loads(buf[pos : pos + frame_len]))
                pos += frame_len
            return result
        obj = pickle.loads(self.shm.buf[_HEADER_SIZE : _HEADER_SIZE + bytes_len])
        return obj

    def _create_or_link_shm(self):
        def _init_buffer(shm):
            # 前4个字节是特殊的计数用途，router写入后，被各个推理进程在拿去所有数据后，减1后归0
            int_view = shm.buf.cast("i")
            int_view[0] = 0
            int_view[1] = 0
            int_view[2] = _MODE_SINGLE_PICKLE

        self.shm = create_or_link_shm(self.name, self.byte_size, init_fn=_init_buffer)
        self.int_view = self.shm.buf.cast("i")
        return
