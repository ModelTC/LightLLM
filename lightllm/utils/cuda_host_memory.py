"""注册已分配的主机内存，供 CUDA 内核直接访问。"""

import mmap
from weakref import finalize

import torch

from lightllm.platform import HardwareBackend, HardwareBackendRuntime, get_hardware_backend, get_runtime
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

HOST_REGISTER_CHUNK_BYTES = 128 * 1024 * 1024


def register_host_memory(address: int, size_bytes: int) -> None:
    """在当前进程中注册指定的主机内存地址范围。"""
    backend: HardwareBackend = get_hardware_backend()
    assert (
        backend.capabilities.supports_host_memory_register
    ), f"{backend.platform_name} backend does not support host memory registration."
    backend.runtime.register_host_memory(address=address, size_bytes=size_bytes)


def unregister_host_memory(address: int) -> None:
    """使用注册时的起始地址注销对应的主机内存区域。"""
    backend: HardwareBackend = get_hardware_backend()
    assert (
        backend.capabilities.supports_host_memory_register
    ), f"{backend.platform_name} backend does not support host memory registration."
    backend.runtime.unregister_host_memory(address=address)


# TODO(cudaHostRegister-fragmentation): 当前调用方（engram/storage.py、bounded_att/utils.py）
# 显式传入 chunked=True 作为规避手段；后续应在解决权重加载造成的宿主机内存碎片问题后，
# 恢复为大块整段（chunked=False）注册。
#
# 问题现象与根因细节：
# 1. 现象：在 DeepSeek-V4.1（EngramHostStorage ~12.67 GB/rank、WindowPagesPool ~205 MiB/rank）
#    或 Qwen4 MoE 启动时，整块调用 cudaHostRegister 会间歇性触发驱动状态 0x1e
#    (NV_ERR_INVALID_ADDRESS) -> torch.cuda.CudaError: invalid argument。实测即便先在权重加载前
#    注册 Engram 成功，权重加载完成后注册 WindowPagesPool 仍可能失败。
# 2. 根因：hf_load_utils.load_hf_weights 通过 safetensors safe_open(mmap) 并发读取数百 GB 权重，
#    向 Linux page cache 灌入大量 4 KiB 文件页并引发内存回收与 buddy allocator 碎片化。
#    在 Linux 5.4（mm/gup.c get_user_pages_longterm）+ NVIDIA 580 驱动（os-mlock.c）下，
#    单次锁页最多按 2 GiB（524,288 页）通过 kcalloc 分配物理连续的临时 VMA 指针数组
#    （2 GiB 需 4 MiB / order-10；205 MiB 亦需 ~410 KiB / order-7）。碎片化导致内核无法满足
#    该连续分配时，部分锁页失败被驱动映射为 invalid argument。
# 3. 当前安全边界：目前启用 chunked=True 的两处调用均只由 Triton UVA 内核（Engram lookup 与
#    copy_bounded_att_tensors / copy_swa_window）直接按指针读写，不走跨段 cudaMemcpy / copy_()。
#    但分段注册存在两项维护约束：新接入方若使用 PyTorch copy_()/.to("cuda") 或 cudaMemcpy
#    跨分段边界会报 cudaErrorInvalidValue；且多段注册在部分场景也可能增加驱动管理开销。
# 4. 后续恢复整块注册（chunked=False）的排查方向：
#    - 权重加载侧（lightllm/common/basemodel/layer_weights/hf_load_utils.py）：在权重读取完成后
#      （多 rank 同步后）对权重文件调用 os.posix_fadvise(..., POSIX_FADV_DONTNEED) 释放 page cache，
#      或探索 O_DIRECT / 顺序预读与限流加载，减少大页与高阶空闲块碎片化；
#    - 分配时机与大页：评估在权重加载前预分配并注册不依赖显存 profiling 的固定大小 CPU 缓冲，
#      以及评估 EngramHostStorage 中 MADV_HUGEPAGE 在碎片场景下的副作用；
#    - 宿主机/内核侧：在 Linux 5.10+ 内核或主动 compact_memory 环境下验证整块注册稳定性后，
#      移除调用方的 chunked=True 并保留本函数对失败日志的提示。
def register_cpu_tensor_storage(tensor: torch.Tensor, *, chunked: bool = False) -> None:
    """锁定张量的底层存储，直到共享该存储的最后一个张量视图被释放。

    默认整块注册，chunked=True 时直接分块注册。失败时不切换模式。
    单次 CUDA 内存拷贝不能跨越多个独立注册的主机内存区域。
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0 or tensor.is_pinned():
        return

    storage = tensor.untyped_storage()
    address = storage.data_ptr()
    device_id: int = get_runtime().current_device()
    end = address + storage.nbytes()
    registered = []
    try:
        while address < end:
            size = end - address
            if chunked:
                # 将块间边界对齐到主机内存页，避免相邻两块重复注册同一页。
                size = min(size, HOST_REGISTER_CHUNK_BYTES - address % mmap.PAGESIZE)
            register_host_memory(address, size)
            registered.append(address)
            address += size
        cleanup = finalize(storage, _unregister_cpu_storage, registered, device_id)
    except BaseException as exc:
        if address < end and isinstance(exc, RuntimeError):
            logger.error(
                f"cudaHostRegister failed for {size} bytes on CUDA device {device_id}: {exc}. "
                "If host memory is fragmented, try running 'echo 1 | sudo tee /proc/sys/vm/compact_memory' "
                "on the Linux host, then restart the service."
            )
        for address in reversed(registered):
            try:
                unregister_host_memory(address)
            except RuntimeError:
                logger.exception("Failed to unregister host memory at %#x", address)
        raise
    # 解释器退出时可能仍有张量在使用这块内存，留给进程退出时统一解除注册。
    cleanup.atexit = False


def _unregister_cpu_storage(addresses: list[int], device_id: int) -> None:
    runtime: HardwareBackendRuntime = get_runtime()
    with runtime.device_context(device=device_id):
        runtime.synchronize(device=device_id)
        for address in reversed(addresses):
            try:
                unregister_host_memory(address)
            except RuntimeError:
                logger.exception("Failed to unregister host memory at %#x", address)
