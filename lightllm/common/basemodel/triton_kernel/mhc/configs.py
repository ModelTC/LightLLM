# SPDX-License-Identifier: Apache-2.0

"""Launch configurations for the shared mHC kernels; arithmetic precision is fixed."""

from typing import Optional

import torch

from lightllm.common.basemodel.prefill_cuda_graph import BreakableCudaGraph
from lightllm.utils.envs_utils import enable_env_vars


def projection_configs():
    return [{"n_splits": splits} for splits in [0, 1, 2, 4, 8, 16, 32, 64]]


def projection_key(x, fn):
    return {"K": x.shape[1], "M": fn.shape[0], "x_dtype": str(x.dtype), "fn_dtype": str(fn.dtype)}


def pre_norm_configs():
    return [{"num_warps": warps, "unroll_sinkhorn": unroll} for warps in [1, 2, 4, 8, 16] for unroll in [True, False]]


def pre_norm_key(x, gemm_partial, norm_weight, streams, sinkhorn_iters):
    return {
        "hidden": x.shape[1] // streams,
        "streams": streams,
        "n_splits": gemm_partial.shape[0],
        "sinkhorn_iters": sinkhorn_iters,
        "x_dtype": str(x.dtype),
        "norm_dtype": str(norm_weight.dtype),
    }


def post_projection_configs():
    return [
        {"n_splits": splits, "BLOCK_M": block_m, "num_warps": warps}
        for splits in [4, 8, 16, 32]
        for block_m in [1, 2, 4, 8]
        for warps in [2, 4, 8]
    ]


def post_projection_key(layer_output, fn):
    return {"hidden": layer_output.shape[1], "x_dtype": str(layer_output.dtype), "fn_dtype": str(fn.dtype)}


def decode_post_pre_configs():
    return [dict(config, norm_num_warps=warps) for config in post_projection_configs() for warps in [4, 8]]


def decode_post_pre_key(layer_output, fn, norm_weight, sinkhorn_iters):
    return dict(post_projection_key(layer_output, fn), norm_dtype=str(norm_weight.dtype), sinkhorn_iters=sinkhorn_iters)


def post_configs():
    return [
        {"BLOCK_H": block_h, "num_warps": warps}
        for block_h in [256, 512, 1024, 2048, 4096]
        for warps in [2, 4, 8]
        if block_h < 4096 or warps >= 4
    ]


def post_key(layer_output, residual_mix, post_mix, streams):
    return {
        "hidden": layer_output.shape[1],
        "streams": streams,
        "x_dtype": str(layer_output.dtype),
        "residual_mix_dtype": None if residual_mix is None else str(residual_mix.dtype),
        "post_mix_dtype": str(post_mix.dtype),
    }


def head_configs():
    return [{"BLOCK_K": block_k, "num_warps": warps} for block_k in [512, 1024, 2048, 4096, 8192] for warps in [4, 8]]


def head_key(x, fn, streams):
    return {
        "hidden": x.shape[1] // streams,
        "streams": streams,
        "x_dtype": str(x.dtype),
        "fn_dtype": str(fn.dtype),
    }


class _MhcAsyncProjState:
    """按 CUDA 设备维护 shifted mHC 副流异步投影的流、待汇合事件与激活状态。"""

    def __init__(self) -> None:
        # 设备号 -> 专用于 mHC 异步投影的 CUDA 副流
        self.streams: dict[int, torch.cuda.Stream] = {}
        # 设备号 -> 副流最近一次投影完成后记录的 CUDA Event，待下一 mHC 边界汇合
        self.pending_events: dict[int, torch.cuda.Event] = {}
        # 设备号 -> 当前 Decode CUDA Graph 捕获是否已激活副流异步投影
        self.armed: dict[int, bool] = {}

    def _dev_idx(self, device: torch.device) -> int:
        return device.index if device.index is not None else torch.cuda.current_device()

    def get_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = self._dev_idx(device)
        stream = self.streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self.streams[idx] = stream
        return stream

    def arm(self, device: torch.device) -> None:
        if device.type != "cuda":
            return
        idx = self._dev_idx(device)
        # 清理此前异常中止捕获时可能残留的旧事件。
        self.pending_events.pop(idx, None)
        # 环境变量 LIGHTLLM_MHC_ASYNC_PROJ（默认 False，重启生效，遵循 enable_env_vars: ON/TRUE/1）：
        # 作用：在完整 Decode CUDA Graph 捕获内将 shifted mHC 的 DeepGEMM 投影与 Sinkhorn 计算派发至副流重叠。
        # 价值：8x H100 B=320（32 <= tokens <= 256, hidden >= 4096）Decode 实测每轮净省约 0.30~0.38 ms。
        # 约束：仅在非 BreakableCudaGraph（完整 Decode 捕获）内激活，避免 Prefill 分段断图时副流未汇合崩溃。
        if (
            enable_env_vars("LIGHTLLM_MHC_ASYNC_PROJ")
            and torch.cuda.is_current_stream_capturing()
            and BreakableCudaGraph.current is None
        ):
            self.armed[idx] = True
        else:
            self.armed[idx] = False

    def is_armed(self, device: torch.device) -> bool:
        if device.type != "cuda" or not enable_env_vars("LIGHTLLM_MHC_ASYNC_PROJ"):
            return False
        if BreakableCudaGraph.current is not None or not torch.cuda.is_current_stream_capturing():
            return False
        idx = self._dev_idx(device)
        return bool(self.armed.get(idx, False))

    def set_pending_event(self, device: torch.device, event: torch.cuda.Event) -> None:
        idx = self._dev_idx(device)
        self.pending_events[idx] = event

    def sync(self, device: torch.device, *, disarm: bool = False) -> None:
        if device.type != "cuda":
            return
        idx = self._dev_idx(device)
        event = self.pending_events.pop(idx, None)
        capturing = torch.cuda.is_current_stream_capturing()
        # 仅在仍处于 CUDA Graph 捕获态时 wait_event；若上次捕获异常中止，丢弃残留 capture 事件避免误等失效事件。
        if event is not None and capturing:
            torch.cuda.current_stream(device).wait_event(event)
        if disarm or not capturing or BreakableCudaGraph.current is not None:
            self.armed[idx] = False


# 进程级单实例，持有每个 CUDA 设备复用的 mHC 副流与待汇合事件状态。
_MHC_ASYNC_STATE = _MhcAsyncProjState()


def get_mhc_proj_stream(device: torch.device) -> torch.cuda.Stream:
    return _MHC_ASYNC_STATE.get_stream(device)


def arm_mhc_async_proj(device: torch.device) -> None:
    _MHC_ASYNC_STATE.arm(device)


def is_mhc_async_armed(device: torch.device) -> bool:
    return _MHC_ASYNC_STATE.is_armed(device)


def set_mhc_pending_event(device: torch.device, event: torch.cuda.Event) -> None:
    _MHC_ASYNC_STATE.set_pending_event(device, event)


def sync_mhc_async_proj(device: torch.device, *, disarm: bool = False) -> None:
    _MHC_ASYNC_STATE.sync(device, disarm=disarm)
