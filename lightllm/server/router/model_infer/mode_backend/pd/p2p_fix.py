"""跨进程张量 IPC 的接收方设备重映射补丁（兼容 CUDA / MUSA / Ascend 等多硬件后端）。

背景问题：
    在多卡 PD 分离 / DP 共享 KV Cache 场景中，发送进程（例如卡 1）把设备张量通过
    ``ForkingPickler`` 序列化为跨进程 IPC 句柄后，接收进程（例如卡 0）在反序列化时，
    PyTorch 及 ``torch_musa`` / ``torch_npu`` 默认会先把设备切回发送方的 ``storage_device``
    （卡 1）再打开 IPC 句柄；这样得到的设备指针归属卡 1 上下文，后续在卡 0 上发射跨卡 P2P
    Triton 算子时可能无法直接访存。

整体流程（分为三个阶段）：
    1. 安装阶段（``install_p2p_tensor_reducer``）：
       在发送进程导出 IPC 资源前，直接包裹 ``ForkingPickler`` 上已注册的原生张量序列化函数，
       保留 CUDA / MUSA / Ascend 各自的原生 IPC 逻辑。
    2. 发送端序列化阶段（``_wrap_with_p2p_rebuild``）：
       先调原生 reducer 产出 ``(rebuild_fn, args)``；若 ``rebuild_fn`` 签名里包含
       ``storage_device`` 参数（如 ``rebuild_cuda_tensor`` / ``rebuild_musa_tensor`` /
       ``rebuild_npu_tensor``），则改由 ``p2p_fix_rebuild_tensor`` 在接收端接管；
       CPU / meta / sparse 等普通张量原样放行。
    3. 接收端反序列化阶段（``p2p_fix_rebuild_tensor``）：
       把序列化参数里的 ``storage_device`` 从发送方卡号替换为接收进程当前活动设备，
       再转发给原生 ``rebuild_fn`` 打开 IPC 句柄并重建张量。
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from multiprocessing.reduction import ForkingPickler
from typing import Any, Callable, Optional

import torch


# ============================================================================
# 阶段一：安装期 —— 包裹 ForkingPickler 上已注册的原生张量序列化函数
# ============================================================================
def install_p2p_tensor_reducer() -> None:
    """幂等安装跨硬件 P2P 张量序列化包装器到 ``ForkingPickler``。

    操作步骤：
        1. 遍历注册在 ``ForkingPickler`` 上的所有 Tensor 类；
        2. 跳过尚未注册或已完成包装的类，避免重复包装；
        3. 直接外包当前原生 reducer（无论是 PyTorch 默认实现还是 ``torch_musa`` /
           ``torch_npu`` 自行注册的 reducer）并重新注册。
    """
    # 标记已经过本模块包装的 reducer，保证多次调用幂等。
    wrapped_attr = "_lightllm_p2p_wrapped"

    def _build_wrapped_reducer(origin_reducer: Callable) -> Callable:
        def _p2p_reducer(tensor: torch.Tensor) -> tuple[Any, ...]:
            reduced = origin_reducer(tensor)
            return _wrap_with_p2p_rebuild(reduced)

        setattr(_p2p_reducer, wrapped_attr, True)
        return _p2p_reducer

    tensor_classes = (*torch._tensor_classes, torch.Tensor, torch.nn.parameter.Parameter)
    # 多个 Tensor 子类通常共用同一个原生 reducer，缓存已包装结果避免重复创建闭包。
    wrapped_by_origin: dict[int, Callable] = {}

    for tensor_cls in tensor_classes:
        origin_reducer = ForkingPickler._extra_reducers.get(tensor_cls)
        if origin_reducer is None or getattr(origin_reducer, wrapped_attr, False):
            continue

        wrapped_reducer = wrapped_by_origin.get(id(origin_reducer))
        if wrapped_reducer is None:
            wrapped_reducer = _build_wrapped_reducer(origin_reducer)
            wrapped_by_origin[id(origin_reducer)] = wrapped_reducer

        ForkingPickler.register(tensor_cls, wrapped_reducer)


# ============================================================================
# 阶段三：接收端反序列化期 —— 将 storage_device 重映射为接收进程当前活动设备
# ============================================================================
def p2p_fix_rebuild_tensor(
    rebuild_fn: Callable,
    device_arg_index: int,
    rebuild_args: tuple[Any, ...],
) -> torch.Tensor:
    """在接收进程中把 IPC 句柄绑定到当前活动设备后，再调用原生重建函数。

    操作步骤：
        1. 读取发送方记录在 ``rebuild_args[device_arg_index]`` 中的原始 ``storage_device``；
        2. 按原参数类型（``torch.device`` / ``str`` / ``int``）替换为接收进程当前活动设备；
        3. 调用原生 ``rebuild_fn``（如 ``rebuild_cuda_tensor`` / ``rebuild_musa_tensor`` /
           ``rebuild_npu_tensor``）在当前卡上下文打开 IPC 句柄并还原张量。
    """
    from lightllm.platform import get_device, get_runtime

    patched_args = list(rebuild_args)
    sender_device = patched_args[device_arg_index]

    # 按原生重建函数期望的设备参数类型做等价替换，避免类型不匹配。
    if isinstance(sender_device, torch.device):
        patched_args[device_arg_index] = get_device()
    elif isinstance(sender_device, str):
        patched_args[device_arg_index] = str(get_device())
    else:
        patched_args[device_arg_index] = get_runtime().current_device()

    return rebuild_fn(*patched_args)


# ============================================================================
# 阶段二：发送端序列化期（内部辅助）—— 拦截含 storage_device 的 IPC 重建调用
# ============================================================================
def _wrap_with_p2p_rebuild(reduced: tuple[Any, ...]) -> tuple[Any, ...]:
    """检查原生 reducer 的 pickle 返回值，按需把重建入口替换为 ``p2p_fix_rebuild_tensor``。

    操作步骤：
        1. 解析原生 reducer 返回的 pickle 元组 ``(rebuild_fn, args, ...)``；
        2. 查询 ``rebuild_fn`` 是否声明了 ``storage_device`` 参数；
        3. 若无（例如 CPU / meta / sparse 张量），原样返回不做任何改动；
        4. 若有（加速卡 IPC 张量），将重建入口替换为 ``p2p_fix_rebuild_tensor``，
           把原 ``rebuild_fn``、参数下标和原 ``args`` 一同打包传给接收端。
    """
    if not isinstance(reduced, tuple) or len(reduced) < 2:
        return reduced
    rebuild_fn, rebuild_args = reduced[0], reduced[1]
    if not callable(rebuild_fn) or not isinstance(rebuild_args, tuple):
        return reduced

    device_arg_index: Optional[int] = _find_storage_device_arg_index(rebuild_fn)
    if device_arg_index is None or device_arg_index >= len(rebuild_args):
        return reduced

    # 保留 pickle 元组可能附带的额外字段（reduced[2:]），只改写前两项 (重建函数, 重建参数)。
    return (p2p_fix_rebuild_tensor, (rebuild_fn, device_arg_index, rebuild_args), *reduced[2:])


@lru_cache(maxsize=None)
def _find_storage_device_arg_index(rebuild_fn: Callable) -> Optional[int]:
    """定位重建函数位置参数中 ``storage_device`` 的下标；不含该参数时返回 ``None``。

    说明：
        - CUDA 的 ``rebuild_cuda_tensor``、MUSA 的 ``rebuild_musa_tensor``、Ascend 的
          ``rebuild_npu_tensor`` 均包含 ``storage_device`` 位置参数（通常为第 6 个参数）；
        - CPU / meta / sparse 等普通张量的 ``rebuild_tensor`` 不含该参数，返回 ``None`` 原样透传。
    """
    try:
        params = list(inspect.signature(rebuild_fn).parameters.values())
    except (TypeError, ValueError):
        return None
    for index, param in enumerate(params):
        if param.name == "storage_device" and param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return index
    return None
