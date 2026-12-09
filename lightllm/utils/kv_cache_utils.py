import torch
import ctypes
import dataclasses
import os
import xxhash
import threading
import concurrent.futures
import numpy as np
import triton
from functools import lru_cache
from lightllm.utils.cuda_host_memory import register_host_memory, unregister_host_memory
from lightllm.utils.envs_utils import (
    get_env_start_args,
    enable_huge_page,
    enable_cpu_cache_numa_interleave,
)
from lightllm.utils.log_utils import init_logger

from typing import List, Tuple, Optional
from tqdm import tqdm
from lightllm.utils.dist_utils import get_current_device_id

logger = init_logger(__name__)


def compute_token_list_hash(tokens: List[int] | np.ndarray, cpu_cache_token_page_size: int) -> List[int]:
    if len(tokens) == 0:
        return []

    # 计算每个分块的哈希值, 但是输入token需要少一个，因为
    # 如果计算所有的token，会导致输入input_len 命中全长的
    # cpu cache, 导致prefill 过程无法有输入来导出下一个输出。
    calcu_num = (len(tokens) - 1) // cpu_cache_token_page_size
    if calcu_num <= 0:
        return []

    total_tokens = calcu_num * cpu_cache_token_page_size
    if (
        isinstance(tokens, np.ndarray)
        and tokens.ndim == 1
        and tokens.dtype in (np.uint64, np.int64)
        and tokens.flags["C_CONTIGUOUS"]
    ):
        # Zero-copy uint64 view: int64 and uint64 share identical 8-byte two's-complement bytes.
        arr_u64 = tokens[:total_tokens].view(np.uint64)
    else:
        arr_u64 = np.asarray(tokens[:total_tokens], dtype=np.uint64)
        if not arr_u64.flags["C_CONTIGUOUS"]:
            arr_u64 = np.ascontiguousarray(arr_u64, dtype=np.uint64)

    mv = memoryview(arr_u64).cast("B")
    step_bytes = cpu_cache_token_page_size * 8
    chunks_hash_value = []
    hsum = xxhash.xxh3_128()

    for i in range(calcu_num):
        start_byte = i * step_bytes
        hsum.update(mv[start_byte : start_byte + step_bytes])
        chunks_hash_value.append(hsum.intdigest())

    return chunks_hash_value


@lru_cache(maxsize=None)
def calcu_cpu_cache_meta() -> "CpuKVCacheMeta":
    args = get_env_start_args()
    assert args.enable_cpu_cache

    from lightllm.utils.cpu_cache_layout import build_cpu_cache_layouts

    layouts = build_cpu_cache_layouts()
    page_bytes = 0
    for layout in layouts.values():
        page_bytes = max(page_bytes, layout.byte_end)
    # State 区间按 8 字节对齐，整个 CPU 物理页再按 16 字节对齐。
    page_bytes = (page_bytes + 15) // 16 * 16
    cpu_cache_meta = CpuKVCacheMeta(
        page_num=0,
        page_bytes=page_bytes,
    )

    bytes_per_gib = 1024 ** 3
    cpu_cache_page_num = int(args.cpu_cache_storage_size * bytes_per_gib / cpu_cache_meta.page_bytes)
    if cpu_cache_page_num < 1:
        message = (
            f"CPU cache capacity is too small: --cpu_cache_storage_size={args.cpu_cache_storage_size:g} GiB, "
            f"but one page ({args.cpu_cache_token_page_size} tokens) requires "
            f"{page_bytes / bytes_per_gib:.6g} GiB ({page_bytes} bytes). "
            "Increase --cpu_cache_storage_size to fit at least one page."
        )
        if args.run_mode == "decode":
            message += " On Decode, you can also set a smaller --cpu_cache_token_page_size aligned to --page_size."
        raise ValueError(message)
    cpu_cache_meta.page_num = cpu_cache_page_num

    logger.info(f"cpu kv cache page num: {cpu_cache_meta.page_num}")

    return cpu_cache_meta


@dataclasses.dataclass
class CpuKVCacheMeta:
    """External byte-page storage, independent of model tensor dimensions."""

    page_num: int
    page_bytes: int

    def __post_init__(self):
        if self.page_num < 0 or self.page_bytes <= 0:
            raise ValueError("CPU cache requires a nonnegative page count and positive page size")

    @property
    def size_bytes(self):
        return self.page_num * self.page_bytes


@lru_cache(maxsize=None)
def create_shm_kv_cache_ptr(key: int, size: int) -> int:
    libc = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libc.so.6", use_errno=True)
    libc.shmget.argtypes = (ctypes.c_long, ctypes.c_size_t, ctypes.c_int)
    libc.shmget.restype = ctypes.c_int
    libc.shmat.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
    libc.shmat.restype = ctypes.c_void_p

    requested_size = size
    use_hugetlb = enable_huge_page()

    shmflg = 0o666 | 0o1000  # 权限和 IPC_CREAT 标志
    if use_hugetlb:
        # 向上对齐到大页大小
        huge_sz = _get_default_hugepage_size()
        size_to_alloc = triton.cdiv(requested_size, huge_sz) * huge_sz
        SHM_HUGETLB = 0o4000
        shmflg |= SHM_HUGETLB
        logger.info(
            f"Using SHM_HUGETLB, hugepage_size={huge_sz} bytes, requested={requested_size}, alloc={size_to_alloc}"
        )
    else:
        size_to_alloc = requested_size
        logger.info(f"Using regular pages, requested={requested_size}, alloc={size_to_alloc}")

    shmid = libc.shmget(key, size_to_alloc, shmflg)
    hugepages_num = (size_to_alloc + 1024 * 1024 * 1024 - 1) // (1024 * 1024 * 1024)
    if shmid < 0:
        err = ctypes.get_errno()
        if use_hugetlb:
            raise Exception(
                f"shmget with SHM_HUGETLB failed (errno={err}). Falling back to regular pages."
                f"You may need to configure hugepages manually, e.g.,"
                f"sudo sed -i 's/^GRUB_CMDLINE_LINUX=\"/& default_hugepagesz=1G \
                    hugepagesz=1G hugepages={hugepages_num}/' /etc/default/grub"
                f"sudo update-grub"
                f"sudo reboot"
            )
        else:
            raise Exception(f"Error creating regular shared memory (errno={err})")

    logger.info(f"Shared memory ID: {shmid}")

    # 附加共享内存
    shm_addr = libc.shmat(shmid, ctypes.c_void_p(0), 0)
    if shm_addr == ctypes.c_void_p(-1).value:
        raise Exception("Error attaching shared memory")
    logger.info(f"Shared cpu kv cache tensor memory at address: {shm_addr}")

    interleave_pages_across_numa_nodes(libc, shm_addr, size_to_alloc)

    # Best-effort memory prefaulting in background to speed up subsequent cudaHostRegister
    def _pre_warm_memory():
        page_size = _get_default_hugepage_size() if use_hugetlb else 4096
        arr = np.ctypeslib.as_array(ctypes.cast(shm_addr, ctypes.POINTER(ctypes.c_uint8)), shape=(size_to_alloc,))
        worker_num = 8
        chunk_size = triton.cdiv(size_to_alloc, worker_num * page_size) * page_size

        def _warm_range(worker_id: int):
            start = worker_id * chunk_size
            end = min(size_to_alloc, start + chunk_size)
            return int(arr[start:end:page_size].sum())

        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_num) as executor:
            volatile_sum = sum(executor.map(_warm_range, range(worker_num)))
        logger.info(f"pre warmed shared memory pages successfully, checksum={volatile_sum})")

    th = threading.Thread(target=_pre_warm_memory, name=f"cpu_cache_pre_warm_{key}", daemon=True)
    th.start()

    return shm_addr


@lru_cache(maxsize=None)
def register_shm_ptr_to_pin(shm_ptr: int, size: int) -> int:
    """Synchronously cudaHostRegister the given [shm_ptr, shm_ptr+size)."""
    chunk_bytes = 128 * 1024 * 1024  # 128M性能最好
    tasks: list[tuple[int, int]] = []
    offset = 0
    while offset < size:
        seg_len = min(chunk_bytes, size - offset)
        tasks.append((offset, seg_len))
        offset += seg_len

    cuda = ctypes.CDLL("/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so")
    cuda.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int]
    cuda.cudaHostGetDevicePointer.restype = ctypes.c_int

    device_id = get_current_device_id()
    torch.cuda.set_device(device_id)
    desc = f"pid {os.getpid()} Registering pinned host memory"

    def _register_one_segment(task: Tuple[int, int]):
        offset, seg_len = task
        torch.cuda.set_device(device_id)
        address = shm_ptr + offset
        try:
            register_host_memory(address, seg_len)
        except RuntimeError as exc:
            raise RuntimeError("Failed to register CPU KV cache memory. Check HugeTLB availability.") from exc
        return address

    futures = []
    try:
        # Keep the worker count consistent with _pre_warm_memory.
        if tasks:
            worker_num = min(8, len(tasks))
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_num) as executor:
                for task in tasks:
                    futures.append(executor.submit(_register_one_segment, task))
                for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=desc):
                    future.result()

        device_ptr = ctypes.c_void_p()
        host_ptr = ctypes.c_void_p(shm_ptr)
        result = cuda.cudaHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)
        if result != 0:
            raise RuntimeError(f"cudaHostGetDevicePointer failed with error code {result}")
    except BaseException:
        # The executor has joined all workers. Undo completed registrations before a retry.
        for future in futures:
            if future.cancelled() or future.exception() is not None:
                continue
            address = future.result()
            try:
                unregister_host_memory(address)
            except Exception:
                logger.exception(f"Failed to unregister CPU KV cache segment at address {address}")
        raise

    logger.info(f"cudaHostGetDevicePointer success, host_ptr={host_ptr.value}, device_ptr={device_ptr.value}")
    return device_ptr.value


@lru_cache(maxsize=None)
def attach_shm_kv_cache_ptr(key: int, size: int) -> int:
    libc = ctypes.CDLL("/usr/lib/x86_64-linux-gnu/libc.so.6", use_errno=True)
    libc.shmget.argtypes = (ctypes.c_long, ctypes.c_size_t, ctypes.c_int)
    libc.shmget.restype = ctypes.c_int
    libc.shmat.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
    libc.shmat.restype = ctypes.c_void_p

    # Try to locate an existing SHM without creating a new one
    shmid = libc.shmget(key, 0, 0)
    if shmid < 0:
        shmid = libc.shmget(key, size, 0)
    if shmid < 0:
        err = ctypes.get_errno()
        raise Exception(f"Error locating existing shared memory (errno={err})")

    shm_addr = libc.shmat(shmid, ctypes.c_void_p(0), 0)
    if shm_addr == ctypes.c_void_p(-1).value:
        err = ctypes.get_errno()
        raise Exception(f"Error attaching shared memory (errno={err})")

    logger.info(f"Attached to SHM key={key}, shmid={shmid}, addr={shm_addr}")

    interleave_pages_across_numa_nodes(libc, shm_addr, size)
    return shm_addr


def _get_default_hugepage_size() -> int:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("Hugepagesize:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return kb * 1024
    except Exception:
        pass
    return 2 * 1024 * 1024


def _get_online_numa_nodes() -> List[int]:
    for path in ("/sys/devices/system/node/has_memory", "/sys/devices/system/node/online"):
        try:
            with open(path, "r") as f:
                online = f.read().strip()
            nodes: List[int] = []
            for part in online.split(","):
                if "-" in part:
                    start, end = part.split("-")
                    nodes.extend(range(int(start), int(end) + 1))
                else:
                    nodes.append(int(part))
            return nodes
        except Exception:
            continue
    return [0]


def interleave_pages_across_numa_nodes(libc, addr: int, size: int) -> bool:
    """为 CPU KV cache 的共享内存映射设置 NUMA 交错分配策略。

    CPU KV cache 使用 SysV SHM 在多个进程间共享。默认的 first-touch 策略会把物理页分配到
    首次触页线程所在的 NUMA 节点；在多 Socket 机器上，后台 prefault 线程的调度位置可能导致
    大量 cache 页集中到单个内存控制器，限制多个 GPU 并发 load/offload 的主机内存带宽。

    本函数通过 ``mbind(MPOL_INTERLEAVE)`` 将映射范围内尚未分配的物理页按页偏移交错放置到
    可用 NUMA 节点。调用方应在首次触页前设置策略：creator 在启动 prefault 线程前调用；
    HugeTLB 的共享策略不会可靠地传播到其他进程的 VMA，因此 attacher 也需要在访问映射前调用。

    调用未设置 ``MPOL_MF_MOVE``，所以只影响后续缺页分配，不迁移已经分配的物理页。该功能默认
    关闭，只有设置 ``LIGHTLLM_ENABLE_NUMA_INTERLEAVE`` 后才会启用；未启用、单 NUMA、不支持的
    架构或 syscall 失败都会安全回退到原有 first-touch 行为。

    Args:
        libc: 使用 ``use_errno=True`` 加载的 libc 对象，用于发起 raw ``mbind`` syscall。
        addr: ``shmat`` 返回的、按页对齐的映射起始虚拟地址。
        size: 需要设置策略的映射长度；HugeTLB 模式下会向上对齐到默认大页大小。

    Returns:
        策略成功安装时返回 ``True``；跳过或安装失败时返回 ``False``。
    """
    MPOL_INTERLEAVE = 3
    SYS_MBIND = {"x86_64": 237, "aarch64": 235}.get(os.uname().machine)

    if not enable_cpu_cache_numa_interleave():
        return False

    if SYS_MBIND is None:
        logger.warning(f"unsupported architecture {os.uname().machine}, skip cpu cache numa interleave")
        return False

    if enable_huge_page():
        huge_sz = _get_default_hugepage_size()
        size = triton.cdiv(size, huge_sz) * huge_sz

    def _mbind(mode, mask):
        nodemask = ctypes.c_ulong(mask)
        libc.syscall.restype = ctypes.c_long
        return libc.syscall(
            ctypes.c_long(SYS_MBIND),
            ctypes.c_void_p(addr),
            ctypes.c_ulong(size),
            ctypes.c_int(mode),
            ctypes.byref(nodemask),
            # Raw syscall ABI decrements maxnode before copying the bitmap.
            # Passing mask width + 1 preserves every bit while copying exactly one c_ulong.
            ctypes.c_ulong(ctypes.sizeof(nodemask) * 8 + 1),
            ctypes.c_uint(0),
        )

    nodes = _get_online_numa_nodes()
    if len(nodes) <= 1:
        return False
    if max(nodes) >= 64:
        logger.warning(f"more than 64 numa nodes ({nodes}), skip cpu cache numa interleave")
        return False
    try:
        ret = _mbind(MPOL_INTERLEAVE, sum(1 << n for n in nodes))
        if ret != 0:
            logger.warning(
                f"mbind MPOL_INTERLEAVE failed (errno={ctypes.get_errno()}), "
                f"cpu kv cache pages will use default first-touch numa policy"
            )
            return False
        logger.info(f"cpu kv cache pages interleaved across numa nodes {nodes}")
        return True
    except Exception as e:
        logger.warning(f"cpu cache numa interleave skipped: {e}")
        return False
