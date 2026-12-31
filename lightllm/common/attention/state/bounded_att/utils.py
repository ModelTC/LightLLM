"""Bounded attention 页池的存储分配策略。"""

from __future__ import annotations

import mmap
from math import prod

import torch

from lightllm.platform import DeviceLike, HardwareBackend, get_device, get_hardware_backend, get_runtime
from lightllm.utils.cuda_host_memory import register_cpu_tensor_storage
from lightllm.utils.envs_utils import get_env_start_args
from lightllm.utils.log_utils import init_logger


logger = init_logger(__name__)

# ========================================================================
# 一、页池分配：普通存储或 DP fetch 所需的共享 pinned 存储
# ========================================================================


def create_page_pool_tensor(
    size: tuple[int, ...],
    dtype: torch.dtype,
    device: DeviceLike = "cpu",
    pin_memory: bool = True,
) -> torch.Tensor:
    """按 DP fetch 开关创建页池 Tensor，保留调用方指定的设备及 pin_memory 行为。

    CPU 页池在启用 DP fetch 时直接使用共享 Storage，避免普通 pinned Tensor
    经 Queue 导出时重新分配共享存储、复制整块页池，并丢失原地址的 CUDA 注册。
    接收进程仍需为自己的共享映射地址注册 CUDA；注册状态不随 Tensor 传递。

    私有和共享 CPU 锁页池都按页对齐边界分段注册。即使 Tensor 连续且
    is_pinned() 为 True，单个槽位也可能跨越多个 CUDA 注册区间。直接用
    copy_() 或 .to("cuda") 搬运跨段数据可能触发 cudaErrorInvalidValue。
    页池与 GPU 之间请使用 copy_bounded_att_tensors 或直接访问映射内存的专用内核。
    """
    device = get_device(device=device)
    pin_memory = pin_memory and device.type == "cpu"
    shared = device.type == "cpu" and get_env_start_args().enable_dp_prompt_cache_fetch
    nbytes = prod(size) * dtype.itemsize
    if pin_memory and nbytes > 0:
        backend: HardwareBackend = get_hardware_backend()
        assert (
            backend.capabilities.supports_host_memory_register
        ), f"{backend.platform_name} backend does not support host memory registration."

    # 私有锁页池使用独立的匿名映射，与共享页池一样分段注册。
    # TODO(cudaHostRegister-fragmentation): 临时启用 chunked=True 规避权重加载后的内存碎片失败；
    # 详见 lightllm/utils/cuda_host_memory.py 中的 TODO，解决加载碎片问题后恢复整块注册。
    if not shared:
        if pin_memory and nbytes > 0:
            mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            tensor = torch.frombuffer(mapping, dtype=dtype).view(size)
            register_cpu_tensor_storage(tensor, chunked=True)
            allocator = "mmap"
        else:
            tensor = torch.empty(size=size, dtype=dtype, device=device)
            allocator = "torch.empty"
        reason = "GPU device allocation" if device.type != "cpu" else "DP prompt cache fetch disabled"
        logger.info(
            f"Allocated bounded attention page pool: shape={size}, dtype={dtype}, bytes={nbytes}, "
            f"device={device}, shared=False, pin_memory={pin_memory}, allocator={allocator}, reason={reason}"
        )
        return tensor

    # 阶段二：直接申请共享字节存储，再绑定无数据区的 Tensor，不经过 share_memory_ 的整块复制。
    # _new_shared 是 PyTorch 私有入口，集中在此使用，便于版本升级时验证或替换。
    storage = torch.UntypedStorage._new_shared(nbytes, device="cpu")
    tensor = torch.empty(size=(0,), dtype=dtype, device="cpu").set_(
        source=storage,
        storage_offset=0,
        size=size,
    )

    # 阶段三：在当前进程原地分段注册，跨段读写使用 copy_bounded_att_tensors。
    # 不调用 tensor.pin_memory()，否则会另建私有 pinned 存储，破坏共享关系。
    # 空页池没有数据，无需注册；显式 pin_memory=False 时仅创建共享 CPU 存储。
    if pin_memory:
        register_page_pool_tensor(tensor=tensor)
    logger.info(
        f"Allocated bounded attention page pool: shape={size}, dtype={dtype}, bytes={nbytes}, "
        f"device=cpu, shared=True, pin_memory={pin_memory}, reason=DP prompt cache fetch; "
        "direct shared allocation avoids a full pool copy during IPC export"
    )
    return tensor


# ========================================================================
# 二、本进程注册：首次创建和跨进程接收复用同一入口
# ========================================================================


def register_page_pool_tensor(tensor: torch.Tensor) -> None:
    """将共享 CPU 存储注册到当前进程，已 pinned、空存储或 GPU Tensor 无需处理。

    接收端必须先选定自己的 CUDA device。按底层 Storage 分段注册，避免多个视图重复注册
    重叠区间；注册状态仅在本进程内有效，同一存储的多个视图共用一次注册。
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0 or tensor.is_pinned():
        return
    backend: HardwareBackend = get_hardware_backend()
    assert (
        backend.capabilities.supports_host_memory_register
    ), f"{backend.platform_name} backend does not support host memory registration."
    assert tensor.is_shared(), "page pool registration requires shared CPU storage"
    # TODO(cudaHostRegister-fragmentation): 解决权重加载碎片问题后恢复整块注册（见 cuda_host_memory.py）。
    register_cpu_tensor_storage(tensor, chunked=True)
    logger.info(
        f"Registered shared bounded attention page pool: bytes={tensor.untyped_storage().nbytes()}, "
        f"device={get_runtime().current_device()}, "
        "flags=Portable|Mapped; registration applies to this process's mapping"
    )
