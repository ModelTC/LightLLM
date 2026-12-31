import ast
import ctypes.util
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import lightllm.platform as platform_pkg
from lightllm.platform import ops as ops_mod
from lightllm.platform.backend import (
    DeviceCapabilities,
    DeviceLike,
    HardwareBackend,
    HardwareBackendGraph,
    HardwareBackendRuntime,
)
from lightllm.platform.backends.ascend import AscendBackend
from lightllm.platform.backends.cuda import CudaBackend
from lightllm.platform.backends.cuda.graph import CudaGraph
from lightllm.platform.backends.cuda.runtime import CudaRuntime
from lightllm.platform.backends.musa import MusaBackend
from lightllm.platform.backends.musa.graph import MusaGraph
from lightllm.platform.backends.musa.runtime import MusaRuntime
from lightllm.platform.ops import OpDispatcher, platform_op
from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs.start_args_type import StartArgs


def test_cli_hardware_platform_roundtrip():
    parser = make_argument_parser()

    default_parsed = parser.parse_args(["--model_dir", "/tmp/dummy"])
    default_args = StartArgs(**vars(default_parsed))
    assert default_args.hardware_platform == "cuda"

    for platform_name in ("musa", "ascend"):
        parsed = parser.parse_args(["--model_dir", "/tmp/dummy", "--hardware_platform", platform_name])
        start_args = StartArgs(**vars(parsed))
        assert start_args.hardware_platform == platform_name

    with pytest.raises(SystemExit):
        parser.parse_args(["--model_dir", "/tmp/dummy", "--hardware_platform", "unsupported_hw"])


def test_resolve_backend_cls_and_unknown_platform():
    assert platform_pkg._resolve_backend_cls(platform_name="cuda") is CudaBackend
    assert platform_pkg._resolve_backend_cls(platform_name="musa") is MusaBackend
    assert platform_pkg._resolve_backend_cls(platform_name="ascend") is AscendBackend

    with pytest.raises(ValueError, match="Unsupported hardware platform"):
        platform_pkg._resolve_backend_cls(platform_name="missing")


def test_op_dispatcher_declaration_only_all_fallback_and_zero_hot_path_lookup(monkeypatch):
    # 1. 纯声明不可直接运行，未注册任何实现时直接抛 NotImplementedError
    monkeypatch.delenv("LIGHTLLM_START_ARGS", raising=False)

    @platform_op()
    def rms_norm(x: int) -> str:
        raise AssertionError("declaration body must never be called")

    assert isinstance(rms_norm, OpDispatcher)
    assert rms_norm.__name__ == "rms_norm"
    with pytest.raises(NotImplementedError, match="has no implementation registered"):
        rms_norm(1)

    with pytest.raises(ValueError, match="platforms must be non-empty"):
        rms_norm.register(platforms=())
    with pytest.raises(ValueError, match="alone for universal fallback"):
        rms_norm.register(platforms=("all", "cuda"))

    # 2. 仅注册 "all" 通用回退实现时，不依赖 LIGHTLLM_START_ARGS 即可直接执行
    @rms_norm.register(platforms=("all",))
    def generic_rms_norm(x: int) -> str:
        return f"all_norm:{x}"

    assert rms_norm(1) == "all_norm:1"

    # 3. 再注册定制平台实现后，优先匹配当前平台，未命中则回退到 "all"
    env_calls = 0
    active_platform = "ascend"

    def _fake_hardware_platform() -> str:
        nonlocal env_calls
        env_calls += 1
        return active_platform

    monkeypatch.setattr(target=ops_mod, name="get_env_hardware_platform", value=_fake_hardware_platform)

    @rms_norm.register(platforms=("ascend",))
    def ascend_rms_norm(x: int) -> str:
        return f"ascend_norm:{x}"

    # 默认禁止重复注册，且多平台部分写入必须原子回滚；同一调用内重复平台名即使 replace=True 也拒绝
    with pytest.raises(ValueError, match="already registered"):
        rms_norm.register(platforms=("rocm", "ascend"))(lambda x: f"dup:{x}")
    with pytest.raises(ValueError, match="Duplicate platform"):
        rms_norm.register(platforms=("ascend", "ascend"), replace=True)(lambda x: f"dup:{x}")

    # 首次调用触发一次 env 读取并绑定，后续热路径直调不再读取 env
    assert rms_norm(2) == "ascend_norm:2"
    assert rms_norm(3) == "ascend_norm:3"
    assert env_calls == 1

    # 显式 replace=True 允许替换已有实现，并自动刷新下一次调用绑定
    @rms_norm.register(platforms=("ascend",), replace=True)
    def fast_ascend_rms_norm(x: int) -> str:
        return f"fast_ascend_norm:{x}"

    assert rms_norm(4) == "fast_ascend_norm:4"
    assert rms_norm(5) == "fast_ascend_norm:5"
    assert env_calls == 2

    # 未定制平台（含失败回滚的 rocm）有 "all" 时回退 "all"，无 "all" 时抛 NotImplementedError
    @platform_op(register_as_all=True)
    def op_with_all(x: int) -> str:
        return f"all:{x}"

    # register_as_all=True 已占 "all" 槽位：再次注册 "all" 默认报错，replace=True 可替换
    with pytest.raises(ValueError, match="already registered"):
        op_with_all.register(platforms=("all",))(lambda x: f"dup_all:{x}")

    op_with_all.register(platforms=("ascend",))(lambda x: f"ascend:{x}")
    with pytest.raises(ValueError, match="already registered"):
        op_with_all.register(platforms=("rocm", "ascend"))(lambda x: f"dup:{x}")

    @platform_op()
    def op_without_all(x: int) -> str:
        raise AssertionError("declaration body must never be called")

    op_without_all.register(platforms=("ascend",))(lambda x: f"ascend:{x}")

    active_platform = "rocm"
    assert op_with_all(7) == "all:7"
    with pytest.raises(NotImplementedError, match="for platform 'rocm'"):
        op_without_all(7)

    # register_as_all=True 允许用 replace=True 替换 "all" 回退实现
    op_with_all.register(platforms=("all",), replace=True)(lambda x: f"all_v2:{x}")
    assert op_with_all(8) == "all_v2:8"


def test_get_hardware_backend_end_to_end(monkeypatch):
    init_count = 0
    is_available_calls = 0

    platform_pkg.get_hardware_backend.cache_clear()
    try:

        @platform_op()
        def e2e_norm(x: int) -> str:
            raise NotImplementedError

        @platform_op(register_as_all=True)
        def e2e_fallback(x: int) -> str:
            return f"all_fallback:{x}"

        class _FakeAscendRuntime(_FakeRuntime):
            def __init__(self) -> None:
                super().__init__(available=False, device_type="npu", dist_backend="hccl")

            def is_available(self) -> bool:
                nonlocal is_available_calls
                is_available_calls += 1
                return self._available

        class _FakeAscendBackend(HardwareBackend):
            platform_name = "ascend"
            runtime_cls = _FakeAscendRuntime
            graph_cls = _FakeGraph

            def __init__(self) -> None:
                nonlocal init_count
                init_count += 1
                super().__init__()

            def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
                return DeviceCapabilities(
                    supports_bf16=True,
                    supports_fp8=False,
                    supports_nvfp4=False,
                    supports_tma=False,
                    supports_graph=True,
                    default_pd_trans_mode="hccl",
                )

        e2e_norm.register(platforms=("ascend",))(lambda x: f"ascend_norm:{x}")

        monkeypatch.setattr(
            target=platform_pkg,
            name="_resolve_backend_cls",
            value=lambda *, platform_name: _FakeAscendBackend,
        )
        monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "ascend")
        monkeypatch.delenv("LIGHTLLM_START_ARGS", raising=False)

        # 获取单例时不提前触发 is_available()（兼容纯 CPU/无卡查询及 fork 前读取元数据）
        first = platform_pkg.get_hardware_backend()
        second = platform_pkg.get_hardware_backend()
        assert first is second
        assert init_count == 1
        assert is_available_calls == 0
        assert first.name == "ascend"
        assert first.runtime.device_type == "npu"
        assert first.runtime.dist_backend == "hccl"
        assert first.capabilities.default_pd_trans_mode == "hccl"
        assert first.runtime.is_available() is False
        assert is_available_calls == 1

        # 验证算子分发：norm 走平台实现，fallback 回退 "all"
        assert e2e_norm(4) == "ascend_norm:4"
        assert e2e_fallback(4) == "all_fallback:4"
    finally:
        platform_pkg.get_hardware_backend.cache_clear()


def test_cuda_and_musa_capabilities_and_runtime_parse(monkeypatch):
    # S-10：MUSA 复用 CUDA 接口，设备类型和可用性由 MUSA 运行时提供。
    assert CudaBackend.__bases__ == (HardwareBackend,)
    assert issubclass(MusaBackend, CudaBackend)
    assert issubclass(MusaRuntime, CudaRuntime)
    assert issubclass(MusaGraph, CudaGraph)
    assert not issubclass(AscendBackend, CudaBackend)

    # 1. 构造期不触发 _detect_capabilities，首次访问 capabilities 时才探测且后续命中缓存
    detect_calls = 0
    orig_detect = CudaBackend._detect_capabilities

    def _counting_detect(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
        nonlocal detect_calls
        detect_calls += 1
        return orig_detect(self, runtime=runtime)

    monkeypatch.setattr(target=CudaBackend, name="_detect_capabilities", value=_counting_detect)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    unavail_cuda = CudaBackend()
    assert detect_calls == 0
    assert type(unavail_cuda.runtime) is CudaRuntime
    assert type(unavail_cuda.graph) is CudaGraph
    first_caps = unavail_cuda.capabilities
    second_caps = unavail_cuda.capabilities
    assert detect_calls == 1
    assert first_caps is second_caps
    assert first_caps == DeviceCapabilities(
        supports_bf16=False,
        supports_fp8=False,
        supports_nvfp4=False,
        supports_tma=False,
        supports_graph=False,
        default_pd_trans_mode="nccl",
    )
    monkeypatch.setattr(target=CudaBackend, name="_detect_capabilities", value=orig_detect)
    monkeypatch.delattr(target=torch, name="musa", raising=False)
    unavail_musa = MusaBackend()
    assert isinstance(unavail_musa.runtime, MusaRuntime)
    assert isinstance(unavail_musa.graph, MusaGraph)
    assert unavail_musa.capabilities.supports_graph is False

    # 2. Ada SM 8.9 -> FP8 True, TMA False, NVFP4 False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device_id=0: "NVIDIA L40S")
    ada_caps = CudaBackend().capabilities
    assert ada_caps.supports_fp8 is True
    assert ada_caps.supports_tma is False
    assert ada_caps.supports_nvfp4 is False
    assert ada_caps.supports_host_memory_register is True

    # 3. Hopper SM 9.0 -> FP8 True, TMA True, NVFP4 False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device_id=0: "NVIDIA H200")
    h200_caps = CudaBackend().capabilities
    assert h200_caps.supports_fp8 is True
    assert h200_caps.supports_tma is True
    assert h200_caps.supports_nvfp4 is False

    # 4. RTX 5090 -> TMA False, NVFP4 True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device_id=0: "NVIDIA GeForce RTX 5090")
    rtx5090_caps = CudaBackend().capabilities
    assert rtx5090_caps.supports_nvfp4 is True
    assert rtx5090_caps.supports_tma is False

    # 5. HIP 环境不误报 NVIDIA FP8/TMA/NVFP4
    monkeypatch.setattr(torch.version, "hip", "6.2")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 4))
    hip_caps = CudaBackend().capabilities
    assert hip_caps.supports_fp8 is False
    assert hip_caps.supports_tma is False
    assert hip_caps.supports_nvfp4 is False

    # 6. torchada 默认保留 CUDA 的可用性结果，MUSA 有卡时仍应能探测设备能力。
    monkeypatch.setattr(target=torch.cuda, name="is_available", value=lambda: False)
    monkeypatch.setattr(target=torch, name="musa", value=SimpleNamespace(is_available=lambda: True), raising=False)
    musa_caps = MusaBackend().capabilities
    assert musa_caps.supports_bf16 is True
    assert musa_caps.supports_fp8 is False
    assert musa_caps.supports_graph is True
    assert musa_caps.supports_host_memory_register is True

    # 7. _parse 校验
    runtime = _FakeRuntime()
    assert runtime._parse(None) is None
    assert runtime._parse(1) == torch.device("cuda", 1)
    assert runtime._parse("cuda") == torch.device("cuda", 0)
    assert runtime._parse("cuda:2") == torch.device("cuda", 2)
    assert runtime._parse(torch.device("cuda", 3)) == torch.device("cuda", 3)

    with pytest.raises(TypeError, match="Invalid device"):
        runtime._parse(True)
    with pytest.raises(ValueError, match="Expected device type"):
        runtime._parse("cpu")

    # 8. get_device_name / current_stream 均经由 _parse 拦截 bool 与跨平台设备
    cuda_runtime = CudaRuntime()
    with pytest.raises(TypeError, match="Invalid device"):
        cuda_runtime.get_device_name(device=True)
    with pytest.raises(TypeError, match="Invalid device"):
        cuda_runtime.current_stream(device=True)
    with pytest.raises(ValueError, match="Expected device type"):
        cuda_runtime.get_device_name(device="cpu")
    with pytest.raises(ValueError, match="Expected device type"):
        cuda_runtime.current_stream(device="cpu")

    # 9. init_process_group 传无索引设备时应先解析出具体卡号再透传给 dist_init_kwargs
    seen_dist_devices: list[torch.device] = []

    class _RecordingInitRuntime(_FakeRuntime):
        def dist_init_kwargs(self, device: torch.device) -> dict[str, object]:
            seen_dist_devices.append(device)
            return {}

    monkeypatch.setattr(target=torch.distributed, name="init_process_group", value=Mock())
    init_runtime = _RecordingInitRuntime()
    init_runtime.init_process_group(host="127.0.0.1", port=12345, rank=0, world_size=1, device="cuda")
    assert seen_dist_devices == [torch.device("cuda", 0)]
    with pytest.raises(ValueError, match="Expected device type"):
        init_runtime.init_process_group(host="127.0.0.1", port=12345, rank=0, world_size=1, device="cpu")


def test_musa_device_binding_and_tensor_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.platform import backend

    class TorchadaDevice:
        def __init__(self, device_type: str, index: int | None = None) -> None:
            self.type = "musa" if device_type == "cuda" else device_type
            self.index = index

    # 仅模拟设备构造，避免在测试进程中永久重命名 PyTorch 的 PrivateUse1 后端。
    monkeypatch.setattr(target=backend, name="torch", value=SimpleNamespace(device=TorchadaDevice))
    bind = Mock()
    init_group = Mock()
    monkeypatch.setattr(target=torch.cuda, name="set_device", value=bind)
    monkeypatch.setattr(target=torch.distributed, name="init_process_group", value=init_group)
    runtime = MusaRuntime()
    runtime.init_process_group(host="127.0.0.1", port=12345, rank=0, world_size=1, device=2)
    bind.assert_called_once()
    device = bind.call_args.args[0]
    assert (device.type, device.index) == ("musa", 2)
    init_group.assert_called_once()
    assert runtime.is_on_device(tensor=SimpleNamespace(device=device))
    assert not runtime.is_on_device(tensor=torch.empty(0, device="cpu"))
    with pytest.raises(ValueError, match="Expected device type 'musa'"):
        runtime.set_device(device="cpu")


def test_musa_availability_is_independent_of_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import device_utils

    runtime = MusaRuntime()
    monkeypatch.setattr(target=torch.cuda, name="is_available", value=lambda: True)
    monkeypatch.setattr(target=torch, name="musa", value=SimpleNamespace(is_available=lambda: False), raising=False)
    assert not runtime.is_available()

    monkeypatch.setattr(target=torch.cuda, name="is_available", value=lambda: False)
    monkeypatch.setattr(target=torch.musa, name="is_available", value=lambda: True)
    monkeypatch.setattr(target=torch.cuda, name="get_device_name", value=lambda device_id: "Moore Threads")
    monkeypatch.setattr(target=platform_pkg, name="get_runtime", value=lambda: runtime)
    device_utils.get_current_device_name.cache_clear()
    try:
        assert device_utils.get_current_device_name() == "Moore_Threads"
    finally:
        device_utils.get_current_device_name.cache_clear()


def test_ascend_backend_placeholder_capabilities_and_runtime(monkeypatch):
    # 未安装 torch_npu 时安全降级，不抛异常
    unavail = AscendBackend()
    assert unavail.name == "ascend"
    assert type(unavail.runtime) is AscendBackend.runtime_cls
    assert type(unavail.graph) is AscendBackend.graph_cls
    assert unavail.runtime.device_type == "npu"
    assert unavail.runtime.dist_backend == "hccl"
    assert unavail.capabilities == DeviceCapabilities(
        supports_bf16=False,
        supports_fp8=False,
        supports_nvfp4=False,
        supports_tma=False,
        supports_graph=False,
        default_pd_trans_mode="hccl",
    )

    # 模拟 torch_npu 可用时返回对应能力画像
    monkeypatch.setattr(target=unavail.runtime.__class__, name="is_available", value=lambda self: True)
    avail = AscendBackend()
    assert avail.capabilities == DeviceCapabilities(
        supports_bf16=True,
        supports_fp8=False,
        supports_nvfp4=False,
        supports_tma=False,
        supports_graph=True,
        default_pd_trans_mode="hccl",
    )


def test_host_memory_registration_default_and_cuda_runtime(monkeypatch):
    # 1. 基类默认抛 NotImplementedError（如未适配的 AscendRuntime / _FakeRuntime）
    fake_runtime = _FakeRuntime()
    with pytest.raises(NotImplementedError, match="register_host_memory"):
        fake_runtime.register_host_memory(address=4096, size_bytes=4096)
    with pytest.raises(NotImplementedError, match="unregister_host_memory"):
        fake_runtime.unregister_host_memory(address=4096)
    with pytest.raises(NotImplementedError, match="get_host_device_pointer"):
        fake_runtime.get_host_device_pointer(address=4096)

    ascend_runtime = AscendBackend.runtime_cls()
    with pytest.raises(NotImplementedError, match="register_host_memory"):
        ascend_runtime.register_host_memory(address=4096, size_bytes=4096)
    with pytest.raises(NotImplementedError, match="unregister_host_memory"):
        ascend_runtime.unregister_host_memory(address=4096)
    with pytest.raises(NotImplementedError, match="get_host_device_pointer"):
        ascend_runtime.get_host_device_pointer(address=4096)

    # 1b. 不支持 supports_host_memory_register 时，cuda_host_memory / kv_cache_utils / engram 入口直接断言失败
    from lightllm.utils import cuda_host_memory

    monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "ascend")
    platform_pkg.get_hardware_backend.cache_clear()
    try:
        with pytest.raises(AssertionError, match="does not support host memory registration"):
            cuda_host_memory.register_host_memory(address=4096, size_bytes=4096)
        with pytest.raises(AssertionError, match="does not support host memory registration"):
            cuda_host_memory.unregister_host_memory(address=4096)
    finally:
        platform_pkg.get_hardware_backend.cache_clear()

    # 2. CudaRuntime 参数校验与 cudart 调用
    calls: list[tuple[str, tuple[int, ...]]] = []

    class _FakeCudaRt:
        def cudaHostRegister(self, address: int, size_bytes: int, flags: int) -> int:
            calls.append(("register", (address, size_bytes, flags)))
            return 0

        def cudaHostUnregister(self, address: int) -> int:
            calls.append(("unregister", (address,)))
            return 0

    class _FakeDevicePtrFn:
        def __call__(self, dev_ptr_ref, host_ptr, flags: int) -> int:
            calls.append(("get_device_ptr", (int(host_ptr.value), int(flags))))
            dev_ptr_ref._obj.value = int(host_ptr.value) + 0x100
            return 0

    class _FakeLib:
        def __init__(self) -> None:
            self.cudaHostGetDevicePointer = _FakeDevicePtrFn()

    monkeypatch.setattr(target=torch.cuda, name="cudart", value=lambda: _FakeCudaRt())
    monkeypatch.setattr(target=torch.cuda, name="check_error", value=lambda err: None)
    monkeypatch.setattr(target=CudaRuntime, name="_load_cudart_lib", value=lambda self: _FakeLib())

    cuda_runtime = CudaRuntime()
    with pytest.raises(AssertionError, match="address must be positive"):
        cuda_runtime.register_host_memory(address=0, size_bytes=4096)
    with pytest.raises(AssertionError, match="size_bytes must be positive"):
        cuda_runtime.register_host_memory(address=4096, size_bytes=0)
    with pytest.raises(AssertionError, match="address must be positive"):
        cuda_runtime.unregister_host_memory(address=0)
    with pytest.raises(AssertionError, match="address must be positive"):
        cuda_runtime.get_host_device_pointer(address=0)

    cuda_runtime.register_host_memory(address=0x1000, size_bytes=4096)
    assert cuda_runtime.get_host_device_pointer(address=0x1000) == 0x1100
    cuda_runtime.unregister_host_memory(address=0x1000)

    assert calls == [
        ("register", (0x1000, 4096, 3)),
        ("get_device_ptr", (0x1000, 0)),
        ("unregister", (0x1000,)),
    ]


@pytest.mark.parametrize("error,device_ptr", [(0, 0x100002100), (1, 0), (0, 0)])
def test_musa_host_mapping_and_rollback(monkeypatch: pytest.MonkeyPatch, error: int, device_ptr: int) -> None:
    from lightllm.utils import cuda_host_memory, kv_cache_utils

    address = 0x100002000
    musart = SimpleNamespace(
        musaError=SimpleNamespace(success=0),
        musaHostRegister=Mock(return_value=0),
        musaHostUnregister=Mock(return_value=0),
    )
    monkeypatch.setattr(target=torch, name="musa", value=SimpleNamespace(musart=lambda: musart), raising=False)
    runtime = MusaRuntime()
    monkeypatch.setattr(target=runtime, name="set_device", value=Mock())
    musa_backend = SimpleNamespace(
        platform_name="musa",
        runtime=runtime,
        capabilities=DeviceCapabilities(
            supports_bf16=True,
            supports_fp8=False,
            supports_nvfp4=False,
            supports_tma=False,
            supports_graph=True,
            supports_host_memory_register=True,
        ),
    )
    monkeypatch.setattr(target=kv_cache_utils, name="get_current_device_id", value=lambda: 0)
    monkeypatch.setattr(target=kv_cache_utils, name="get_hardware_backend", value=lambda: musa_backend)
    monkeypatch.setattr(target=cuda_host_memory, name="get_hardware_backend", value=lambda: musa_backend)

    def get_pointer(out: object, host: ctypes.c_void_p, flags: int) -> int:
        assert host.value == address and flags == 0
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = device_ptr
        return error

    # 模拟进程符号未导出且只有版本化运行库（无系统 ldconfig / 开发软链接）的部署。
    find_library = Mock(return_value=None)
    load_library = Mock(
        side_effect=[
            SimpleNamespace(),
            OSError("no libmusart.so"),
            SimpleNamespace(musaHostGetDevicePointer=get_pointer),
        ]
    )
    monkeypatch.setattr(target=ctypes.util, name="find_library", value=find_library)
    monkeypatch.setattr(target=ctypes, name="CDLL", value=load_library)

    # 跳过地址缓存，逐例验证成功映射和失败时的自动注销。
    register = kv_cache_utils.register_shm_ptr_to_pin.__wrapped__
    if error or not device_ptr:
        with pytest.raises(RuntimeError, match="musaHostGetDevicePointer"):
            register(shm_ptr=address, size=8192)
    else:
        assert register(shm_ptr=address, size=8192) == device_ptr
        musart.musaHostUnregister.assert_not_called()
        runtime.unregister_host_memory(address=address)
    musart.musaHostRegister.assert_called_once_with(address, 8192, 3)
    musart.musaHostUnregister.assert_called_once_with(address)
    find_library.assert_called_once_with("musart")
    assert [call.args[0] for call in load_library.call_args_list] == [None, "libmusart.so", "libmusart.so.4"]


@pytest.mark.parametrize(
    "backend_cls, device_type", [(CudaBackend, "cuda"), (MusaBackend, "musa"), (AscendBackend, "npu")]
)
def test_assert_on_device_reports_expected_and_actual_device(
    monkeypatch: pytest.MonkeyPatch, backend_cls: type[HardwareBackend], device_type: str
) -> None:
    backend = backend_cls()
    monkeypatch.setattr(target=platform_pkg, name="get_hardware_backend", value=lambda: backend)
    with pytest.raises(AssertionError, match=rf"^token_indices must be on {device_type}, got cpu$"):
        platform_pkg.assert_on_device(tensor=torch.empty(0, device="cpu"), name="token_indices")


def test_runtime_device_helpers_and_package_shortcuts(monkeypatch):
    # 1. 各后端 visible_devices_env 契约
    assert CudaRuntime().visible_devices_env == "CUDA_VISIBLE_DEVICES"
    assert MusaRuntime().visible_devices_env == "MUSA_VISIBLE_DEVICES"
    assert AscendBackend.runtime_cls().visible_devices_env == "ASCEND_RT_VISIBLE_DEVICES"

    # 2. CudaRuntime.device_context 与 memory_allocated 走 _parse 校验
    recorded: list[tuple[str, object]] = []
    monkeypatch.setattr(target=torch.cuda, name="current_device", value=lambda: 0)
    monkeypatch.setattr(
        target=torch.cuda,
        name="device",
        value=lambda dev: (recorded.append(("device", dev)), nullcontext())[1],
    )
    monkeypatch.setattr(
        target=torch.cuda,
        name="memory_allocated",
        value=lambda *args: (recorded.append(("mem", args)), 4096)[1],
    )
    monkeypatch.setattr(
        target=torch.cuda,
        name="memory_reserved",
        value=lambda *args: (recorded.append(("reserved", args)), 8192)[1],
    )
    monkeypatch.setattr(
        target=torch.cuda,
        name="max_memory_reserved",
        value=lambda *args: (recorded.append(("max_reserved", args)), 16384)[1],
    )
    monkeypatch.setattr(
        target=torch.cuda,
        name="reset_peak_memory_stats",
        value=lambda *args: recorded.append(("reset_peak", args)),
    )

    cuda_rt = CudaRuntime()
    with cuda_rt.device_context(1):
        pass
    assert cuda_rt.memory_allocated() == 4096
    assert cuda_rt.memory_allocated(2) == 4096
    assert cuda_rt.memory_reserved() == 8192
    assert cuda_rt.memory_reserved(2) == 8192
    assert cuda_rt.max_memory_reserved() == 16384
    assert cuda_rt.max_memory_reserved(2) == 16384
    cuda_rt.reset_peak_memory_stats()
    cuda_rt.reset_peak_memory_stats(2)
    assert recorded == [
        ("device", torch.device("cuda", 1)),
        ("mem", (None,)),
        ("mem", (torch.device("cuda", 2),)),
        ("reserved", (None,)),
        ("reserved", (torch.device("cuda", 2),)),
        ("max_reserved", (None,)),
        ("max_reserved", (torch.device("cuda", 2),)),
        ("reset_peak", (None,)),
        ("reset_peak", (torch.device("cuda", 2),)),
    ]
    with pytest.raises(ValueError, match="Expected device type"):
        cuda_rt.device_context("cpu")
    with pytest.raises(TypeError, match="Invalid device"):
        cuda_rt.memory_allocated(True)

    # 3. 顶层快捷封装：get_runtime / get_device / is_on_device / to_device
    cpu_runtime = _FakeRuntime(available=True, device_type="cpu", dist_backend="gloo")

    class _FakeCpuBackend(HardwareBackend):
        platform_name = "cpu_test"
        runtime_cls = _FakeRuntime
        graph_cls = _FakeGraph

        def __init__(self) -> None:
            self._runtime = cpu_runtime
            self._graph = _FakeGraph()
            self._capabilities = None

        def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
            return DeviceCapabilities(
                supports_bf16=False,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
            )

    platform_pkg.get_hardware_backend.cache_clear()
    try:
        monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "cpu_test")
        monkeypatch.delenv("LIGHTLLM_START_ARGS", raising=False)
        monkeypatch.setattr(
            target=platform_pkg,
            name="_resolve_backend_cls",
            value=lambda *, platform_name: _FakeCpuBackend,
        )

        assert platform_pkg.get_runtime() is cpu_runtime
        assert platform_pkg.get_device() == torch.device("cpu", 0)
        assert platform_pkg.get_device(device=0) == torch.device("cpu", 0)
        assert platform_pkg.get_device(device=2) == torch.device("cpu", 2)
        assert platform_pkg.get_device(device="cpu") == torch.device("cpu")
        meta_dev = torch.device("meta")
        assert platform_pkg.get_device(device=meta_dev) is meta_dev

        t = torch.zeros(4, dtype=torch.float32, device="cpu")
        assert platform_pkg.is_on_device(t) is True
        assert platform_pkg.to_device(tensor=t, non_blocking=True).device.type == "cpu"
        assert platform_pkg.to_device(tensor=t, device=0).device.type == "cpu"
        assert platform_pkg.to_device(tensor=t, device="cpu") is t
        assert platform_pkg.to_device(tensor=t, device=meta_dev).device == meta_dev

        # 不同 device_type 返回 False
        cuda_fake = _FakeRuntime(available=True, device_type="cuda", dist_backend="nccl")
        assert cuda_fake.is_on_device(t) is False
    finally:
        platform_pkg.get_hardware_backend.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real cudaHostRegister roundtrip")
def test_cuda_runtime_real_host_memory_register_roundtrip():
    runtime = CudaRuntime()
    buf = torch.empty(1024, dtype=torch.float32, device="cpu")
    storage = buf.untyped_storage()
    address = storage.data_ptr()
    size_bytes = storage.nbytes()
    runtime.register_host_memory(address=address, size_bytes=size_bytes)
    try:
        assert buf.is_pinned()
        assert runtime.is_on_device(buf) is False
        device_ptr = runtime.get_host_device_pointer(address=address)
        assert device_ptr > 0
        with runtime.device_context(0):
            gpu_buf = runtime.to_device(tensor=buf, device=0, non_blocking=True)
            runtime.synchronize(0)
            assert runtime.is_on_device(gpu_buf) is True
            assert runtime.memory_allocated(0) >= size_bytes
    finally:
        runtime.unregister_host_memory(address=address)


def test_platform_package_has_no_upward_imports_or_module_globals():
    platform_root = Path(__file__).resolve().parents[2] / "lightllm" / "platform"
    forbidden_prefixes = ("lightllm.models", "lightllm.server")
    allowed_module_bindings = {"logger", "__all__", "DeviceLike"}
    allowed_typing_factories = {"TypeVar", "ParamSpec"}
    import_violations: list[str] = []
    global_violations: list[str] = []

    for py_file in sorted(platform_root.rglob("*.py")):
        rel_path = py_file.relative_to(platform_root)
        tree = ast.parse(source=py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden_prefixes):
                        import_violations.append(f"{rel_path}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module.startswith(forbidden_prefixes):
                    import_violations.append(f"{rel_path}:{node.lineno} imports {node.module}")

        for node in tree.body:
            if isinstance(node, ast.Assign):
                is_typing_def = (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in allowed_typing_factories
                )
                if is_typing_def:
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id not in allowed_module_bindings:
                        global_violations.append(f"{rel_path}:{node.lineno} assigns module global {target.id!r}")
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id not in allowed_module_bindings:
                    global_violations.append(f"{rel_path}:{node.lineno} assigns module global {node.target.id!r}")

    assert import_violations == [], f"Layer-0 lightllm/platform must not import upper layers: {import_violations}"
    assert global_violations == [], f"lightllm/platform must not define module-level globals: {global_violations}"


def test_int_device_resolution_uses_platform_get_device(
    kv_allocator_environment: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import lightllm.common.attention.state.manager as state_manager_mod
    import lightllm.common.basemodel.layer_infer.cache_tensor_manager as cache_mgr_mod
    from lightllm.common.attention.state.full_att import GQAAttentionConfig, GQAFullAttentionState, create_gqa_state
    from lightllm.common.rope.config import RopeConfig
    from lightllm.common.rope.rope import Rope, get_rope

    seen_backend_device_ids: list[DeviceLike | None] = []

    # 这里只验证设备解析，CPU 测试无需分配锁页内存。
    monkeypatch.setattr(
        target=state_manager_mod,
        name="FullAttKVAllocator",
        value=partial(state_manager_mod.FullAttKVAllocator, pin_memory=False),
    )

    class _RecordingRuntime(_FakeRuntime):
        def target_device(self, device: DeviceLike | None = None) -> torch.device:
            seen_backend_device_ids.append(device)
            return torch.device("cpu")

    class _RecordingBackend(HardwareBackend):
        platform_name = "cpu_test"
        runtime_cls = _RecordingRuntime
        graph_cls = _FakeGraph

        def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
            return DeviceCapabilities(
                supports_bf16=False,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
            )

    platform_pkg.get_hardware_backend.cache_clear()
    monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "cpu_test")
    monkeypatch.setattr(
        target=platform_pkg,
        name="_resolve_backend_cls",
        value=lambda *, platform_name: _RecordingBackend,
    )

    try:
        # 1. AttentionStateManager.allocate_storage: int / None 走后端 target_device，"cpu" 不触发后端探测
        gqa_cfg = GQAAttentionConfig(
            logical_layer_groups=((0,),),
            global_head_num=1,
            head_dim=4,
            dtype=torch.float32,
        )
        state = create_gqa_state(config=gqa_cfg, device=2)
        assert seen_backend_device_ids == [2]
        assert state.device == torch.device("cpu")
        for dev, expected_calls in ((0, [0]), (None, [None]), ("cpu", [])):
            seen_backend_device_ids.clear()
            mgr = state_manager_mod.AttentionStateManager(request_capacity=2)
            state = GQAFullAttentionState(layout_config=gqa_cfg, page_size=1, device="cpu")
            mgr.register_state(model_role="main", state=state)
            mgr.finish_state_registration()
            mgr.allocate_storage(token_capacity=4, page_size=1, big_page_tokens=0, device=dev)
            assert seen_backend_device_ids == expected_calls
            assert state.device == torch.device("cpu")

        with pytest.raises(TypeError):
            _FakeRuntime().target_device(device=True)

        # 2. CacheTensorManager.alloc_tensor: int / None 走后端 target_device，"cpu" 不触发后端探测
        cache_mgr = cache_mgr_mod.CacheTensorManager()
        seen_backend_device_ids.clear()
        t_int = cache_mgr.alloc_tensor(shape=(2, 4), data_type=torch.float32, device=0)
        t_none = cache_mgr.alloc_tensor(shape=(2, 4), data_type=torch.float32, device=None)
        t_cpu = cache_mgr.alloc_tensor(shape=(2, 4), data_type=torch.float32, device="cpu")
        assert seen_backend_device_ids == [0, None]
        assert t_int.device == t_none.device == t_cpu.device == torch.device("cpu")

        # 3. Rope / get_rope: int / None 走后端 target_device，"cpu" 不触发后端探测
        rope_cfg = RopeConfig.from_hf_config(model_config={"rope_theta": 10000.0}, head_dim=8, max_position=16)
        Rope.clear_cache()
        try:
            seen_backend_device_ids.clear()
            r_int = get_rope(config=rope_cfg, dtype=torch.float32, device=0)
            r_none = get_rope(config=rope_cfg, dtype=torch.float32, device=None)
            r_cpu = get_rope(config=rope_cfg, dtype=torch.float32, device="cpu")
            assert seen_backend_device_ids == [0, None]
            assert r_int.cos_cached.device == r_none.cos_cached.device == r_cpu.cos_cached.device == torch.device("cpu")
        finally:
            Rope.clear_cache()
    finally:
        platform_pkg.get_hardware_backend.cache_clear()


def test_hardware_platform_env_decoupled_from_start_args(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils.envs_utils import get_env_hardware_platform, set_env_hardware_platform

    monkeypatch.delenv("LIGHTLLM_START_ARGS", raising=False)
    monkeypatch.delenv("LIGHTLLM_HARDWARE_PLATFORM", raising=False)
    platform_pkg.get_hardware_backend.cache_clear()
    try:
        assert get_env_hardware_platform() == "cuda"
        assert isinstance(platform_pkg.get_hardware_backend(), CudaBackend)

        # 独立脚本或外部进程可直接通过环境变量 LIGHTLLM_HARDWARE_PLATFORM 指定硬件平台
        monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "  ASCEND ")
        platform_pkg.get_hardware_backend.cache_clear()
        assert get_env_hardware_platform() == "ascend"
        assert isinstance(platform_pkg.get_hardware_backend(), AscendBackend)
        assert platform_pkg.get_runtime().visible_devices_env == "ASCEND_RT_VISIBLE_DEVICES"

        # CLI 与 StartArgs 保持固定默认值 "cuda"，不反向读取环境变量
        parser = make_argument_parser()
        parsed_default = parser.parse_args(["--model_dir", "/tmp/dummy"])
        assert parsed_default.hardware_platform == "cuda"
        assert StartArgs().hardware_platform == "cuda"

        # 独立函数 set_env_hardware_platform 直接写入 LIGHTLLM_HARDWARE_PLATFORM，不依赖 LIGHTLLM_START_ARGS
        set_env_hardware_platform(platform_name="  MUSA ")
        platform_pkg.get_hardware_backend.cache_clear()
        assert get_env_hardware_platform() == "musa"
        assert isinstance(platform_pkg.get_hardware_backend(), MusaBackend)
        assert platform_pkg.get_runtime().visible_devices_env == "MUSA_VISIBLE_DEVICES"

        with pytest.raises(AssertionError, match="non-empty"):
            set_env_hardware_platform(platform_name="   ")
    finally:
        platform_pkg.get_hardware_backend.cache_clear()


def test_bucketed_weight_sender_cleanup_without_start_args(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils.rl.bucketed_weight_transfer import BucketedWeightSender

    monkeypatch.delenv("LIGHTLLM_START_ARGS", raising=False)
    platform_pkg.get_hardware_backend.cache_clear()

    calls: list[str] = []

    class _AscendTrackedRuntime(_FakeRuntime):
        def __init__(self) -> None:
            super().__init__(device_type="npu", dist_backend="hccl")

        def empty_cache(self) -> None:
            calls.append("empty_cache")

    class _AscendTrackedBackend(HardwareBackend):
        platform_name = "ascend"
        runtime_cls = _AscendTrackedRuntime
        graph_cls = _FakeGraph

        def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
            return DeviceCapabilities(
                supports_bf16=True,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=False,
            )

    class _MusaTrackedRuntime(MusaRuntime):
        def empty_cache(self) -> None:
            calls.append("empty_cache")

    class _MusaTrackedBackend(HardwareBackend):
        platform_name = "musa"
        runtime_cls = _MusaTrackedRuntime
        graph_cls = _FakeGraph

        def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
            return DeviceCapabilities(
                supports_bf16=True,
                supports_fp8=False,
                supports_nvfp4=False,
                supports_tma=False,
                supports_graph=True,
            )

    monkeypatch.setattr(target=torch.cuda, name="ipc_collect", value=lambda: calls.append("cuda_ipc_collect"))
    monkeypatch.setattr(
        target=torch,
        name="musa",
        value=SimpleNamespace(ipc_collect=lambda: calls.append("musa_ipc_collect")),
        raising=False,
    )

    try:
        # Ascend 默认空实现 ipc_collect，仅执行 empty_cache
        monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "ascend")
        monkeypatch.setattr(
            target=platform_pkg,
            name="_resolve_backend_cls",
            value=lambda *, platform_name: _AscendTrackedBackend,
        )
        platform_pkg.get_hardware_backend.cache_clear()
        sender = BucketedWeightSender(zmq_handle="ipc:///tmp/unused-test-rl.sock", use_shm=True)
        sender._cleanup()
        assert calls == ["empty_cache"]

        # MUSA 释放后必须调用 ipc_collect 回收共享显存块
        calls.clear()
        monkeypatch.setenv("LIGHTLLM_HARDWARE_PLATFORM", "musa")
        monkeypatch.setattr(
            target=platform_pkg,
            name="_resolve_backend_cls",
            value=lambda *, platform_name: _MusaTrackedBackend,
        )
        platform_pkg.get_hardware_backend.cache_clear()
        sender_musa = BucketedWeightSender(zmq_handle="ipc:///tmp/unused-test-rl.sock", use_shm=False)
        sender_musa._cleanup()
        assert calls == ["musa_ipc_collect", "empty_cache"]
    finally:
        platform_pkg.get_hardware_backend.cache_clear()


def test_get_current_device_name_uses_platform_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import device_utils

    class _NamedRuntime(_FakeRuntime):
        def get_device_name(self, device: DeviceLike | None = None) -> str:
            return "NVIDIA GeForce RTX 4090"

    monkeypatch.setattr(target=platform_pkg, name="get_runtime", value=lambda: _NamedRuntime(available=True))
    device_utils.get_current_device_name.cache_clear()
    try:
        assert device_utils.get_current_device_name() == "NVIDIA_GeForce_RTX_4090_D"
    finally:
        device_utils.get_current_device_name.cache_clear()

    monkeypatch.setattr(target=platform_pkg, name="get_runtime", value=lambda: _FakeRuntime(available=False))
    try:
        assert device_utils.get_current_device_name() is None
    finally:
        device_utils.get_current_device_name.cache_clear()


def test_is_sm100_gpu_skips_cuda_capability_on_non_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import device_utils

    monkeypatch.setattr(target=device_utils, name="is_nvidia", value=lambda: False)
    monkeypatch.setattr(
        target=torch.cuda,
        name="get_device_capability",
        value=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not probe CUDA capability")),
    )
    device_utils.is_sm100_gpu.cache_clear()
    try:
        assert device_utils.is_sm100_gpu() is False
    finally:
        device_utils.is_sm100_gpu.cache_clear()


def test_set_env_start_args_does_not_probe_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import envs_utils

    monkeypatch.setattr(
        target=torch.cuda,
        name="is_available",
        value=lambda: (_ for _ in ()).throw(AssertionError("set_env_start_args must not probe torch.cuda")),
    )
    monkeypatch.delenv(name="LIGHTLLM_START_ARGS", raising=False)
    envs_utils.set_env_start_args({"model_dir": "/tmp/fake"})
    assert os.environ["LIGHTLLM_START_ARGS"] == '{"model_dir": "/tmp/fake"}'


@pytest.mark.parametrize("device", [0, "npu", "npu:0"])
def test_ascend_runtime_lazy_imports_torch_npu_only_on_npu_calls(
    monkeypatch: pytest.MonkeyPatch, device: DeviceLike
) -> None:
    from lightllm.platform.backends.ascend import runtime as ascend_runtime_mod

    imported: list[str] = []
    fake_npu = SimpleNamespace(
        device_count=lambda: 8,
        NPUGraph=lambda: "fake_npu_graph",
    )

    def _fake_import(name: str):
        imported.append(name)
        monkeypatch.setattr(target=torch, name="npu", value=fake_npu, raising=False)
        return SimpleNamespace()

    monkeypatch.delattr(target=torch, name="npu", raising=False)
    monkeypatch.setattr(target=ascend_runtime_mod.importlib, name="import_module", value=_fake_import)

    # 构造与纯元数据读取不得触发 torch_npu 导入
    backend = AscendBackend()
    runtime = backend.runtime
    graph = backend.graph
    monkeypatch.setattr(target=platform_pkg, name="get_hardware_backend", value=lambda: backend)
    assert runtime.device_type == "npu"
    assert runtime.dist_backend == "hccl"
    assert runtime.visible_devices_env == "ASCEND_RT_VISIBLE_DEVICES"
    cpu_tensor = torch.zeros(1, device="cpu")
    assert runtime.is_on_device(tensor=cpu_tensor) is False
    assert runtime.target_device(device="cpu") == cpu_tensor.device
    assert runtime.to_device(tensor=cpu_tensor, device=cpu_tensor.device) is cpu_tensor
    assert platform_pkg.get_device(device="cpu") == cpu_tensor.device
    assert platform_pkg.get_device(device="meta") == torch.device("meta")
    with pytest.raises(TypeError, match="Invalid device"):
        runtime.target_device(device=True)
    with pytest.raises(TypeError, match="Invalid device"):
        runtime._parse(True)
    assert imported == []

    # 首次按卡号或 NPU 字符串解析时必须先加载 torch_npu，避免更改测试进程的 PrivateUse1 注册。
    def resolve_device(self: HardwareBackendRuntime, device: DeviceLike | None = None) -> torch.device:
        assert imported == ["torch_npu"]
        return torch.device("meta", 0)

    monkeypatch.setattr(target=HardwareBackendRuntime, name="target_device", value=resolve_device)
    assert platform_pkg.get_device(device=device) == torch.device("meta", 0)
    assert imported == ["torch_npu"]

    # 已注册 torch.npu 后，后续 runtime / graph 调用直接复用，不再重复导入
    assert runtime.device_count() == 8
    assert graph.create_graph() == "fake_npu_graph"
    assert imported == ["torch_npu"]


def test_device_name_predicates_return_false_when_runtime_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import device_utils

    class _UnavailableRuntime(_FakeRuntime):
        def get_device_name(self, device: DeviceLike | None = None) -> str:
            raise AssertionError("unavailable runtime must not query device name")

    monkeypatch.setattr(target=platform_pkg, name="get_runtime", value=lambda: _UnavailableRuntime(available=False))
    for fn in (device_utils.is_tesla, device_utils.is_hopper, device_utils.is_4090):
        fn.cache_clear()
    try:
        assert device_utils.is_tesla() is False
        assert device_utils.is_hopper() is False
        assert device_utils.is_4090() is False
    finally:
        for fn in (device_utils.is_tesla, device_utils.is_hopper, device_utils.is_4090):
            fn.cache_clear()


def test_get_pdl_launch_kwargs_disabled_on_non_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import custom_kernel_utis, device_utils

    monkeypatch.setattr(target=device_utils, name="is_nvidia", value=lambda: False)
    monkeypatch.setattr(
        target=torch.cuda,
        name="get_device_capability",
        value=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not query CUDA capability")),
    )
    custom_kernel_utis.get_pdl_launch_kwargs.cache_clear()
    try:
        assert custom_kernel_utis.get_pdl_launch_kwargs(device=torch.device("cpu")) == {"USE_PDL": False}
    finally:
        custom_kernel_utis.get_pdl_launch_kwargs.cache_clear()


def test_pinned_h2d_copier_skips_native_cuda_batch_on_non_cuda_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.common import cuda_wrapper

    fake_stream = SimpleNamespace(cuda_stream=0, device=torch.device("cpu"))

    class _MusaStreamRuntime(_FakeRuntime):
        def current_stream(self, device: DeviceLike | None = None):
            return fake_stream

        def create_stream(self, **kwargs):
            raise AssertionError("non-CUDA runtime should not create CUDA native upload stream")

    monkeypatch.setattr(target=cuda_wrapper, name="get_runtime", value=lambda: _MusaStreamRuntime(device_type="musa"))
    monkeypatch.setattr(target=cuda_wrapper.PinnedH2DBatchCopier, name="_native_batch_available", value=True)
    monkeypatch.setattr(target=cuda_wrapper.PinnedH2DBatchCopier, name="_upload_streams", value={})

    dst = torch.zeros(4, dtype=torch.int32)
    src = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    cuda_wrapper.PinnedH2DBatchCopier.copy_async(dst_gpu_tensors=[dst], src_pinned_tensors=[src])
    assert torch.equal(dst, src)
    assert cuda_wrapper.PinnedH2DBatchCopier._upload_streams == {}


def test_p2p_fix_wraps_native_non_cuda_reducer_and_remaps_storage_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from multiprocessing.reduction import ForkingPickler
    from lightllm.server.router.model_infer.mode_backend.pd import p2p_fix

    rebuilt_calls: list[tuple] = []

    def _fake_rebuild_npu_tensor(
        tensor_cls,
        tensor_size,
        tensor_stride,
        tensor_offset,
        storage_cls,
        dtype,
        storage_device,
        storage_handle,
    ):
        rebuilt_calls.append((tensor_cls, storage_device, storage_handle))
        return "rebuilt_npu_tensor"

    def _fake_native_npu_reduce(tensor: torch.Tensor):
        if tensor.numel() == 0:
            return (lambda x: x, (tensor.shape,))
        return (
            _fake_rebuild_npu_tensor,
            (type(tensor), tensor.size(), tensor.stride(), 0, object, tensor.dtype, 3, b"npu_handle"),
        )

    class _ReceiverRuntime(_FakeRuntime):
        def current_device(self) -> int:
            return 1

    orig_reducers = dict(ForkingPickler._extra_reducers)
    try:
        ForkingPickler.register(torch.Tensor, _fake_native_npu_reduce)
        p2p_fix.install_p2p_tensor_reducer()
        # 重复安装必须幂等，不得二次包裹
        first_wrapped = ForkingPickler._extra_reducers[torch.Tensor]
        p2p_fix.install_p2p_tensor_reducer()
        assert ForkingPickler._extra_reducers[torch.Tensor] is first_wrapped

        # 含 storage_device 的原生后端重建函数在接收端重定向到当前活动设备
        monkeypatch.setattr(target=platform_pkg, name="get_runtime", value=lambda: _ReceiverRuntime(device_type="npu"))
        rebuild_fn, rebuild_args = first_wrapped(torch.zeros(4))
        assert rebuild_fn is p2p_fix.p2p_fix_rebuild_tensor
        assert rebuild_fn(*rebuild_args) == "rebuilt_npu_tensor"
        assert rebuilt_calls == [(torch.Tensor, 1, b"npu_handle")]

        # 不含 storage_device 的普通重建函数原样透传
        passthrough_fn, passthrough_args = first_wrapped(torch.empty(0))
        assert passthrough_fn is not p2p_fix.p2p_fix_rebuild_tensor
        assert passthrough_fn(*passthrough_args) == torch.Size([0])
    finally:
        ForkingPickler._extra_reducers.clear()
        ForkingPickler._extra_reducers.update(orig_reducers)


def test_cache_tensor_manager_hit_skips_get_device(monkeypatch: pytest.MonkeyPatch) -> None:
    import lightllm.common.basemodel.layer_infer.cache_tensor_manager as cache_mgr_mod

    get_device_calls: list[object] = []

    def _recording_get_device(device=None):
        get_device_calls.append(device)
        return torch.device("cpu")

    monkeypatch.setattr(target=cache_mgr_mod, name="get_device", value=_recording_get_device)
    mgr = cache_mgr_mod.CacheTensorManager()
    monkeypatch.setattr(target=cache_mgr_mod, name="g_cache_manager", value=mgr)
    mgr.cache_env_in()
    try:
        t1 = mgr.alloc_tensor(shape=(4, 8), data_type=torch.float32)
        assert get_device_calls == [None]
        del t1
        # 缓存命中路径不得再次触发 get_device()
        t2 = mgr.alloc_tensor(shape=(4, 8), data_type=torch.float32)
        assert get_device_calls == [None]
        assert t2.shape == (4, 8)
    finally:
        mgr.cache_env_out()


def test_lm_head_weight_overrides_musa_forward_and_platform_op_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.common.basemodel.layer_weights.meta_weights import platform_op
    from lightllm.common.basemodel.layer_weights.meta_weights.embedding_weight import LMHeadWeight
    from lightllm.utils.rl import torch_cuda_ipc

    # 1. LMHeadWeight 必须定义独立 _musa_forward，不得继承 EmbeddingWeight._musa_forward
    assert "_musa_forward" in LMHeadWeight.__dict__

    # 2. PlatformAwareOp 直接通过 get_hardware_backend().platform_name 路由（支持 ascend / musa 等多后端）
    class _DummyOp(platform_op.PlatformAwareOp):
        def _native_forward(self):
            return "native"

        def _cuda_forward(self):
            return "cuda"

        def _ascend_forward(self):
            return "ascend"

    monkeypatch.setattr(
        target=platform_op,
        name="get_env_start_args",
        value=lambda: SimpleNamespace(enable_torch_fallback=False, enable_triton_fallback=False),
    )
    monkeypatch.setattr(
        target=platform_op,
        name="get_hardware_backend",
        value=lambda: SimpleNamespace(platform_name="ascend"),
    )
    op = _DummyOp()
    assert op.platform_name == "ascend"
    assert op._forward() == "ascend"

    # 3. 缺少 .uuid 的设备属性（如 Ascend NPU）安全回退为 "<device_type>-<index>"
    fake_runtime = SimpleNamespace(device_type="npu", get_device_properties=lambda device: SimpleNamespace(name="NPU"))
    monkeypatch.setattr(target=torch_cuda_ipc, name="get_runtime", value=lambda: fake_runtime)
    assert torch_cuda_ipc.cuda_device_to_uuid(device=2) == "npu-2"


def test_bucketed_weight_sender_cleans_shm_on_handshake_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils.rl import bucketed_weight_transfer as bwt

    fake_shm = SimpleNamespace(buf=bytearray(16), close=Mock(), unlink=Mock())
    monkeypatch.setattr(target=bwt, name="create_shared_memory", value=lambda size, name: fake_shm)
    monkeypatch.setattr(
        target=bwt,
        name="get_runtime",
        value=lambda: _FakeRuntime(device_type="npu"),
    )

    sender = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/unused-test-rl.sock", bucket_size_mb=1, use_shm=True)
    sender.socket = SimpleNamespace(
        send_pyobj=Mock(side_effect=RuntimeError("zmq handshake failed")),
        recv=Mock(),
        close=Mock(),
    )
    with pytest.raises(RuntimeError, match="zmq handshake failed"):
        try:
            sender._init_buffer()
        finally:
            sender._cleanup()
    fake_shm.close.assert_called_once()
    fake_shm.unlink.assert_called_once()


def test_bucketed_weight_shm_cleanup_preserves_error_without_buffer_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import uuid

    from lightllm.utils.rl import bucketed_weight_transfer as bwt

    monkeypatch.setattr(target=bwt, name="get_runtime", value=lambda: _FakeRuntime(device_type="npu"))

    # 1. Sender 使用真实 SharedMemory：send_pyobj 失败时 _cleanup 不应触发 BufferError
    sender = bwt.BucketedWeightSender(zmq_handle="ipc:///tmp/unused-test-rl.sock", bucket_size_mb=1, use_shm=True)
    sender.bucket_size = 64
    sender.socket = SimpleNamespace(
        send_pyobj=Mock(side_effect=RuntimeError("sender zmq disconnect")),
        recv=Mock(),
        close=Mock(),
    )
    with pytest.raises(RuntimeError, match="sender zmq disconnect"):
        try:
            sender._init_buffer()
        finally:
            sender._cleanup()
    assert sender.buffer is None
    assert sender.shm is None

    # 2. Receiver 使用真实 SharedMemory：send 确认失败时 _cleanup 不应触发 BufferError
    shm_name = f"test_bw_recv_{uuid.uuid4().hex}"
    owner_shm = bwt.create_shared_memory(size=64, name=shm_name)
    try:
        receiver = bwt.BucketedWeightReceiver(
            zmq_handle="ipc:///tmp/unused-test-rl.sock",
            device=torch.device("cpu"),
            use_shm=True,
        )
        receiver.socket = SimpleNamespace(
            recv_pyobj=Mock(return_value={"name": shm_name, "size": 64}),
            send=Mock(side_effect=RuntimeError("receiver zmq disconnect")),
            close=Mock(),
        )
        with pytest.raises(RuntimeError, match="receiver zmq disconnect"):
            try:
                receiver._init_buffer()
            finally:
                receiver._cleanup()
        assert receiver.buffer is None
        assert receiver.shm is None
    finally:
        owner_shm.close()
        owner_shm.unlink()


def test_process_profiler_nvtx_fails_fast_on_non_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.utils import profiler as profiler_mod

    for device_type in ("musa", "npu"):
        monkeypatch.setattr(
            target=profiler_mod, name="get_runtime", value=lambda dt=device_type: _FakeRuntime(device_type=dt)
        )
        with pytest.raises(NotImplementedError, match=f"got '{device_type}'"):
            profiler_mod.ProcessProfiler(mode="nvtx", name="test", use_multi_thread=True)


def test_loop_int4_embedding_packed_zeros_uses_target_device() -> None:
    from lightllm.models.sensenova_loop.layer_weights.awq_weight import LoopINT4EmbeddingWeight

    embedding = LoopINT4EmbeddingWeight.__new__(LoopINT4EmbeddingWeight)
    embedding.weight_name = "model.embed_tokens.weight"
    embedding.vocab_size = 4
    embedding.tp_vocab_start_id = 0
    embedding.tp_vocab_end_id = 4
    embedding.device_id_ = 999  # 若仍误用裸 int .to(device_id_) 将在 CUDA 路径报错
    embedding.qzeros = torch.empty((4, 2), dtype=torch.uint8, device="cpu")
    embedding.loaded = set()

    packed_zeros = torch.tensor([[0x21], [0x43], [0x65], [0x87]], dtype=torch.int32)
    embedding.load_hf_weights({"model.embed_tokens.qzeros": packed_zeros})
    assert "qzeros" in embedding.loaded
    assert embedding.qzeros.device.type == "cpu"
    assert embedding.qzeros.tolist() == [[1, 2], [3, 4], [5, 6], [7, 8]]


def test_downstream_triton_wrappers_use_assert_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightllm.common.attention.backend.kernels.gdn.replayssm.replayssm_cursor import advance_cursor
    from lightllm.common.attention.backend.kernels.gdn.replayssm.ssm_acceptance import commit_ssm_prefix
    from lightllm.common.basemodel.triton_kernel.kv_move import copy_kv_buffer_to_kv_buffer

    fake_backend = SimpleNamespace(runtime=_FakeRuntime(device_type="musa"))
    monkeypatch.setattr(target=platform_pkg, name="get_hardware_backend", value=lambda: fake_backend)

    cpu_i32 = torch.zeros((2,), dtype=torch.int32)
    with pytest.raises(AssertionError, match="reqs must be on musa, got cpu"):
        commit_ssm_prefix(cpu_i32, cpu_i32, cpu_i32, cpu_i32, cpu_i32)

    with pytest.raises(AssertionError, match="reqs must be on musa, got cpu"):
        advance_cursor(SimpleNamespace(), cpu_i32, torch.zeros((3,), dtype=torch.int32))

    with pytest.raises(AssertionError, match="src_mem_index must be on musa, got cpu"):
        copy_kv_buffer_to_kv_buffer(cpu_i32, cpu_i32, torch.zeros((1, 2, 4)))


def test_non_module_multimodal_models_omit_cuda_and_hollow_to() -> None:
    from lightllm.models.gemma3.gemma3_visual import Gemma3VisionModel
    from lightllm.models.gemma4.gemma4_visual import Gemma4VisionModel
    from lightllm.models.internvl.internvl_visual import InternVLVisionModel
    from lightllm.models.vit.model import VisionTransformer
    from lightllm.models.whisper.whisper_audio import WhisperAudioModel

    for cls in (Gemma3VisionModel, Gemma4VisionModel, InternVLVisionModel, VisionTransformer, WhisperAudioModel):
        assert not issubclass(cls, torch.nn.Module)
        assert not hasattr(cls, "cuda")
        assert not hasattr(cls, "to")


class _FakeRuntime(HardwareBackendRuntime):
    def __init__(
        self,
        available: bool = True,
        device_type: str = "cuda",
        dist_backend: str = "nccl",
    ) -> None:
        self._available = available
        self._device_type = device_type
        self._dist_backend = dist_backend

    # --- 平台标识与分布式通信 ---
    @property
    def device_type(self) -> str:
        return self._device_type

    @property
    def dist_backend(self) -> str:
        return self._dist_backend

    @property
    def visible_devices_env(self) -> str:
        return "CUDA_VISIBLE_DEVICES"

    # --- 设备探测与上下文管理 ---
    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        return 1

    def current_device(self) -> int:
        return 0

    def set_device(self, device) -> None:
        return None

    def device_context(self, device):
        return nullcontext()

    def get_device_name(self, device: DeviceLike | None = None) -> str:
        return "fake"

    def get_device_properties(self, device):
        return None

    # --- 显存与锁页主机内存 ---
    def mem_get_info(self, device) -> tuple[int, int]:
        return (0, 0)

    def memory_allocated(self, device=None) -> int:
        return 0

    def memory_reserved(self, device=None) -> int:
        return 0

    def max_memory_reserved(self, device=None) -> int:
        return 0

    def reset_peak_memory_stats(self, device=None) -> None:
        return None

    def empty_cache(self) -> None:
        return None

    # --- 流、事件与同步 ---
    def create_stream(self, **kwargs):
        return None

    def stream(self, stream):
        raise NotImplementedError

    def current_stream(self, device: DeviceLike | None = None):
        return None

    def create_event(self, **kwargs):
        return None

    def synchronize(self, device=None) -> None:
        return None

    # --- 随机数状态 ---
    def manual_seed_all(self, seed: int) -> None:
        return None


class _FakeGraph(HardwareBackendGraph):
    def create_graph(self):
        return None

    def graph(self, graph_obj, pool=None, stream=None):
        raise NotImplementedError

    def graph_pool_handle(self):
        return None

    def is_capturing(self) -> bool:
        return False
