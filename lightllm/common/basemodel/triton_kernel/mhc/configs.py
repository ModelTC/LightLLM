# SPDX-License-Identifier: Apache-2.0

"""Launch configurations for the shared mHC kernels; arithmetic precision is fixed."""

import ctypes
from typing import Any

import torch

from lightllm.common.basemodel.prefill_cuda_graph import BreakableCudaGraph
from lightllm.common.tbo import TboScheduler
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


# --- shifted mHC 副流异步投影状态管理 ---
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


class _MhcAsyncProjState:
    """按 CUDA 设备维护 shifted mHC 副流异步投影的流、待汇合事件与激活状态。"""

    def __init__(self) -> None:
        # 设备号 -> 专用于 mHC 异步投影的 CUDA 副流，由 _hc_shifted_post_pre_norm_async 复用
        self.streams: dict[int, torch.cuda.Stream] = {}
        # 设备号 -> (副流最近一次投影完成后记录的 CUDA Event, 所属捕获会话 ID)，待下一 mHC 边界汇合
        self.pending_events: dict[int, tuple[torch.cuda.Event, int]] = {}
        # 设备号 -> 已激活副流异步投影的 Decode CUDA Graph 捕获会话 ID（非 0 表示捕获中）
        self.armed_capture_ids: dict[int, int] = {}
        # 懒加载的 CUDA Driver API cuStreamGetCaptureInfo_v2 句柄（False 表示当前环境不可用）
        self._cu_stream_get_capture_info: Any = None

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
        # 约束：仅在非 BreakableCudaGraph 且非 TboScheduler 微批交错的完整 Decode 捕获内激活，
        #       避免 Prefill 分段断图或双微批协程切换时副流未汇合或跨微批事件串扰。
        if (
            enable_env_vars("LIGHTLLM_MHC_ASYNC_PROJ")
            and BreakableCudaGraph.current is None
            and not TboScheduler.is_active()
        ):
            capture_id = self._current_capture_id(device)
            if capture_id != 0:
                self.armed_capture_ids[idx] = capture_id
                return
        self.armed_capture_ids.pop(idx, None)

    def is_armed(self, device: torch.device) -> bool:
        if device.type != "cuda" or not self.armed_capture_ids:
            return False
        if (
            not enable_env_vars("LIGHTLLM_MHC_ASYNC_PROJ")
            or BreakableCudaGraph.current is not None
            or TboScheduler.is_active()
        ):
            return False
        idx = self._dev_idx(device)
        armed_id = self.armed_capture_ids.get(idx)
        if armed_id is None:
            return False
        return self._current_capture_id(device) == armed_id

    def set_pending_event(self, device: torch.device, event: torch.cuda.Event) -> None:
        if device.type != "cuda":
            return
        idx = self._dev_idx(device)
        self.pending_events[idx] = (event, self._current_capture_id(device))

    def sync(self, device: torch.device, *, disarm: bool = False) -> None:
        if not self.pending_events and not self.armed_capture_ids:
            return
        if device.type != "cuda":
            return
        idx = self._dev_idx(device)
        pending = self.pending_events.pop(idx, None)
        capture_id = self._current_capture_id(device)
        can_join = capture_id != 0 and BreakableCudaGraph.current is None and not TboScheduler.is_active()
        # 仅当处于同一有效 Decode 捕获会话时 wait_event；异常中止捕获残留的旧事件直接丢弃，避免污染新捕获。
        if pending is not None and can_join:
            event, event_capture_id = pending
            if event_capture_id == capture_id:
                torch.cuda.current_stream(device).wait_event(event)
        if disarm or not can_join or self.armed_capture_ids.get(idx) != capture_id:
            self.armed_capture_ids.pop(idx, None)

    def _dev_idx(self, device: torch.device) -> int:
        return device.index if device.index is not None else torch.cuda.current_device()

    def _current_capture_id(self, device: torch.device) -> int:
        if self._cu_stream_get_capture_info is None:
            try:
                libcuda = ctypes.CDLL("libcuda.so.1")
                fn = libcuda.cuStreamGetCaptureInfo_v2
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                ]
                fn.restype = ctypes.c_int
                self._cu_stream_get_capture_info = fn
            except (OSError, AttributeError):
                self._cu_stream_get_capture_info = False

        fn = self._cu_stream_get_capture_info
        if fn:
            status = ctypes.c_int(0)
            capture_id = ctypes.c_uint64(0)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            err = fn(ctypes.c_void_p(stream_ptr), ctypes.byref(status), ctypes.byref(capture_id), None, None, None)
            if err == 0 and status.value == 1:
                return int(capture_id.value)
            return 0
        return -1 if torch.cuda.is_current_stream_capturing() else 0


# 进程级单实例，持有每个 CUDA 设备复用的 mHC 副流与待汇合事件状态。
_MHC_ASYNC_STATE = _MhcAsyncProjState()
