import numpy as np
import os
import ctypes
import struct
from typing import List
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

LIGHTLLM_TOKEN_HASH_LIST_SIZE = int(os.getenv("LIGHTLLM_TOKEN_HASH_LIST_SIZE", 2048))


class TokenHashList(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("items", ctypes.c_uint64 * (LIGHTLLM_TOKEN_HASH_LIST_SIZE * 2)),  # 存储128位哈希,每个哈希用2个uint64
        ("size", ctypes.c_int),  # 队列大小(表示哈希的数量,非uint64数量)
    ]

    def __init__(self):
        # 初始化头和尾
        self.size = 0
        return

    def is_empty(self):
        return self.size == 0

    def is_full(self):
        return self.size == LIGHTLLM_TOKEN_HASH_LIST_SIZE

    def fill(self, data: List[int]):
        if len(data) > LIGHTLLM_TOKEN_HASH_LIST_SIZE:
            logger.warning(
                f"Queue capcity is smaller than data size ({len(data)} > {LIGHTLLM_TOKEN_HASH_LIST_SIZE}), "
                f"remove tail to write"
            )
            data = data[0:LIGHTLLM_TOKEN_HASH_LIST_SIZE]
        if len(data) == 0:
            self.size = 0
            return
        hash_array = np.asarray(data, dtype=object)
        low_bits = (hash_array & 0xFFFFFFFFFFFFFFFF).astype(np.uint64)
        high_bits = (hash_array >> 64).astype(np.uint64)
        self.items[0 : len(data) * 2 : 2] = low_bits
        self.items[1 : len(data) * 2 : 2] = high_bits
        self.size = len(data)
        return

    def clear(self):
        self.size = 0

    def get_all(self):
        size = int(self.size)
        if size <= 0:
            return []
        max_size = len(self.items) // 2
        if size > max_size:
            raise ValueError(f"TokenHashList size {size} exceeds capacity {max_size}")
        raw = ctypes.string_at(ctypes.addressof(self.items), size * 16)
        u64s = struct.unpack(f"<{size * 2}Q", raw)
        return [(h << 64) | lo for lo, h in zip(u64s[0::2], u64s[1::2])]


class CpuCachePageList(ctypes.Structure):
    _pack_ = 4
    _fields_ = [
        ("items", ctypes.c_int * LIGHTLLM_TOKEN_HASH_LIST_SIZE),  # 元素静态数组
        ("size", ctypes.c_int),  # 队列大小
    ]

    def __init__(self):
        # 初始化头和尾
        self.size = 0
        return

    def is_empty(self):
        return self.size == 0

    def is_full(self):
        return self.size == LIGHTLLM_TOKEN_HASH_LIST_SIZE

    def fill(self, data: List[int]):
        assert self.size == 0
        assert len(data) <= LIGHTLLM_TOKEN_HASH_LIST_SIZE
        self.items[0 : len(data)] = data
        self.size = len(data)
        return

    def clear(self):
        self.size = 0

    def get_all(self):
        return list(self.items[0 : self.size])


class TokenPageLenList(CpuCachePageList):
    """
    用于记录 CPU cache 每个 page 对应的真实 prefix token 数量，支持 hybrid 模型 CPU cache 的
    的最后一个页面的非满页面的碎片化处理。
    """

    pass
