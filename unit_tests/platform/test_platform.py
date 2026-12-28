import ast
from pathlib import Path
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend import selector
from lightllm.common.attention.backend.backend import DecodeAttentionBackend, PrefillAttentionBackend
from lightllm.common.attention.backend.backends.gqa.gqa_intxkv import IntXKVAttConfig
from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig
import lightllm.platform as platform_pkg
from lightllm.platform import ops as ops_mod
from lightllm.platform import plugin as plugin_mod
from lightllm.platform.backend import (
    DeviceCapabilities,
    HardwareBackend,
    HardwareBackendGraph,
    HardwareBackendRuntime,
)
from lightllm.platform.backends.ascend import AscendBackend
from lightllm.platform.backends.cuda_like import CudaBackend, MusaBackend
from lightllm.platform.ops import OpDispatcher, platform_op
from lightllm.platform.plugin import load_plugins
from lightllm.platform.registry import PlatformRegistry
from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs.start_args_type import StartArgs
from unit_tests.common.attention.build_info import build_info, gqa_att


def test_cli_hardware_platform_and_extra_plugins_roundtrip():
    parser = make_argument_parser()

    default_parsed = parser.parse_args(["--model_dir", "/tmp/dummy"])
    default_args = StartArgs(**vars(default_parsed))
    assert default_args.hardware_platform == "cuda"
    assert default_args.extra_plugins is None

    # 外部硬件平台名不再受 choices=["cuda", "musa"] 写死限制
    parsed = parser.parse_args(
        [
            "--model_dir",
            "/tmp/dummy",
            "--hardware_platform",
            "ascend",
            "--extra_plugins",
            "fast_ops,custom_att",
        ]
    )
    start_args = StartArgs(**vars(parsed))
    assert start_args.hardware_platform == "ascend"
    assert start_args.extra_plugins == "fast_ops,custom_att"


def test_registry_register_load_and_validation(monkeypatch):
    # 直接实例化独立的 PlatformRegistry，无需 monkeypatch 全局状态
    registry = PlatformRegistry()
    assert registry.has(name="fake") is False

    mod = types.ModuleType("_test_platform_reg_mod")

    class _GoodBackend(HardwareBackend):
        platform_name = "fake"

    class _NotBackend:
        pass

    class _WrongNameBackend(HardwareBackend):
        platform_name = "other"

    mod.GoodBackend = _GoodBackend
    mod.NotBackend = _NotBackend
    mod.NotClass = object()
    mod.WrongNameBackend = _WrongNameBackend
    monkeypatch.setitem(dic=sys.modules, name="_test_platform_reg_mod", value=mod)

    registry.register(name="fake", backend="_test_platform_reg_mod:GoodBackend")
    assert registry.has(name="fake") is True
    assert registry.load_backend_cls(name="fake") is _GoodBackend

    with pytest.raises(ValueError, match="already registered"):
        registry.register(name="fake", backend="_test_platform_reg_mod:GoodBackend")
    with pytest.raises(ValueError, match="module.path:ClassName"):
        registry.register(name="bad_fmt", backend="pkg.mod.FakeBackend")
    with pytest.raises(RuntimeError, match="not registered"):
        registry.load_backend_cls(name="missing")

    registry.register(name="not_sub", backend="_test_platform_reg_mod:NotBackend")
    registry.register(name="not_cls", backend="_test_platform_reg_mod:NotClass")
    registry.register(name="wrong_name", backend="_test_platform_reg_mod:WrongNameBackend")
    with pytest.raises(TypeError, match="HardwareBackend subclass"):
        registry.load_backend_cls(name="not_sub")
    with pytest.raises(TypeError, match="HardwareBackend subclass"):
        registry.load_backend_cls(name="not_cls")
    with pytest.raises(ValueError, match="does not match"):
        registry.load_backend_cls(name="wrong_name")

    # 验证默认注册表内置包含 cuda 与 musa
    PlatformRegistry.get_default.cache_clear()
    try:
        default_registry = PlatformRegistry.get_default()
        assert default_registry.has(name="cuda") is True
        assert default_registry.has(name="musa") is True
    finally:
        PlatformRegistry.get_default.cache_clear()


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

    def _fake_start_args():
        nonlocal env_calls
        env_calls += 1
        return SimpleNamespace(hardware_platform=active_platform)

    monkeypatch.setattr(target=ops_mod, name="get_env_start_args", value=_fake_start_args)

    @rms_norm.register(platforms=("ascend",))
    def ascend_rms_norm(x: int) -> str:
        return f"ascend_norm:{x}"

    # 默认禁止重复注册，且多平台部分写入必须原子回滚
    with pytest.raises(ValueError, match="already registered"):
        rms_norm.register(platforms=("rocm", "ascend"))(lambda x: f"dup:{x}")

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


def test_load_plugins_order_dedupe_and_fail_fast(monkeypatch):
    events: list[str] = []

    def _make_loader(tag: str):
        def _load():
            events.append(f"load:{tag}")

            def _register() -> None:
                events.append(f"run:{tag}")

            return _register

        return _load

    # 故意以与指定顺序相反返回 entry_points，验证严格按入参顺序加载并去重
    fake_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(name="plugin_b", group="lightllm.plugins", loader=_make_loader("b")),
            _FakeEntryPoint(name="plugin_a", group="lightllm.plugins", loader=_make_loader("a")),
        ]
    )
    monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: fake_eps)

    # 缺少任一插件时必须在加载任何前序插件之前报错（零副作用）
    with pytest.raises(RuntimeError, match="missing_p"):
        load_plugins(names="plugin_a,missing_p")
    assert events == []

    # 合法列表严格按传入顺序加载并去重
    load_plugins(names="plugin_a, plugin_b, plugin_a")
    assert events == ["load:a", "run:a", "load:b", "run:b"]

    # 重名 entry point 必须在加载前拦截
    dup_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(name="dup", group="lightllm.plugins", loader=lambda: (lambda: None)),
            _FakeEntryPoint(name="dup", group="lightllm.plugins", loader=lambda: (lambda: None)),
        ]
    )
    monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: dup_eps)
    with pytest.raises(RuntimeError, match="Duplicate plugin"):
        load_plugins(names="dup")


def test_get_hardware_backend_end_to_end_external_platform_and_extra_plugin(monkeypatch):
    monkeypatch.setattr(target=selector, name="_REGISTRY", value=dict(selector._REGISTRY))
    monkeypatch.setattr(target=selector, name="runtime_is_available", value=lambda **kwargs: True)

    init_count = 0
    extra_loaded_count = 0
    available = False

    PlatformRegistry.get_default.cache_clear()
    platform_pkg.get_hardware_backend.cache_clear()
    try:

        @platform_op()
        def e2e_norm(x: int) -> str:
            raise NotImplementedError

        @platform_op()
        def e2e_act(x: int) -> str:
            raise NotImplementedError

        @platform_op(register_as_all=True)
        def e2e_fallback(x: int) -> str:
            return f"all_fallback:{x}"

        fake_backend_mod = types.ModuleType("_test_e2e_ascend_backend")

        class _FakeAscendBackend(HardwareBackend):
            platform_name = "ascend"

            def __init__(self) -> None:
                nonlocal init_count
                init_count += 1
                super().__init__(
                    runtime=_FakeRuntime(available=available, device_type="npu", dist_backend="hccl"),
                    graph=_FakeGraph(),
                    capabilities=DeviceCapabilities(
                        supports_bf16=True,
                        supports_fp8=False,
                        supports_nvfp4=False,
                        supports_tma=False,
                        supports_graph=True,
                        default_pd_trans_mode="hccl",
                    ),
                )

        fake_backend_mod.AscendBackend = _FakeAscendBackend
        monkeypatch.setitem(dic=sys.modules, name="_test_e2e_ascend_backend", value=fake_backend_mod)

        def _register_ascend_platform() -> None:
            PlatformRegistry.get_default().register(name="ascend", backend="_test_e2e_ascend_backend:AscendBackend")
            e2e_norm.register(platforms=("ascend",))(lambda x: f"ascend_norm:{x}")
            e2e_act.register(platforms=("ascend",))(lambda x: f"ascend_act:{x}")
            selector.register_attention_backend(
                att_config_cls=GQAAttConfig,
                phase="prefill",
                name="ascend_fa",
                backend_classes=_FakePrefillAttentionBackend,
                prepend_auto_priority=True,
            )

        def _register_fast_extra() -> None:
            nonlocal extra_loaded_count
            extra_loaded_count += 1
            e2e_act.register(platforms=("ascend",), replace=True)(lambda x: f"fast_ascend_act:{x}")

        fake_eps = _FakeEntryPoints(
            [
                _FakeEntryPoint(name="ascend", group="lightllm.plugins", loader=lambda: _register_ascend_platform),
                _FakeEntryPoint(name="ascend_fast", group="lightllm.plugins", loader=lambda: _register_fast_extra),
                _FakeEntryPoint(name="broken", group="lightllm.plugins", loader=lambda: (lambda: None)),
            ]
        )
        monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: fake_eps)

        # 插件入口忘记注册对应平台时直接报错
        monkeypatch.setattr(
            target=platform_pkg,
            name="get_env_start_args",
            value=lambda: SimpleNamespace(hardware_platform="broken", extra_plugins=None),
        )
        with pytest.raises(RuntimeError, match="not registered"):
            platform_pkg.get_hardware_backend()

        monkeypatch.setattr(
            target=platform_pkg,
            name="get_env_start_args",
            value=lambda: SimpleNamespace(hardware_platform="ascend", extra_plugins="ascend_fast"),
        )
        monkeypatch.setattr(
            target=ops_mod,
            name="get_env_start_args",
            value=lambda: SimpleNamespace(hardware_platform="ascend", extra_plugins="ascend_fast"),
        )

        # 硬件不可用时快速失败且不被 lru_cache 缓存，且不会触发 --extra_plugins 加载
        with pytest.raises(RuntimeError, match="is not available"):
            platform_pkg.get_hardware_backend()
        assert init_count == 1
        assert extra_loaded_count == 0

        # 第二次恢复可用后（平台已注册不再重复加载平台插件），加载 extra_plugins 并缓存单例
        available = True

        first = platform_pkg.get_hardware_backend()
        second = platform_pkg.get_hardware_backend()
        assert first is second
        assert init_count == 2
        assert extra_loaded_count == 1
        assert first.name == "ascend"
        assert first.runtime.device_type == "npu"
        assert first.runtime.dist_backend == "hccl"
        assert first.capabilities.default_pd_trans_mode == "hccl"

        # 验证算子分发：norm 走平台插件，act 被 --extra_plugins 以 replace=True 替换，fallback 回退 "all"
        assert e2e_norm(4) == "ascend_norm:4"
        assert e2e_act(4) == "fast_ascend_act:4"
        assert e2e_fallback(4) == "all_fallback:4"

        # 验证外部平台插件注册的 Attention Backend 直接进入 BackendSelector
        gqa_cfg = gqa_att(num_heads=8, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16)
        args = SimpleNamespace(att_backend={}, mtp_step=0, enable_ep_moe=False)
        selected = selector.BackendSelector(args, build_info=build_info()).select(
            att_config=gqa_cfg,
            phase="prefill",
            microbatch_index=0,
        )
        assert isinstance(selected, _FakePrefillAttentionBackend)
    finally:
        platform_pkg.get_hardware_backend.cache_clear()
        PlatformRegistry.get_default.cache_clear()


def test_register_attention_backend_in_selector(monkeypatch):
    monkeypatch.setattr(selector, "_REGISTRY", dict(selector._REGISTRY))
    monkeypatch.setattr(selector, "runtime_is_available", lambda **kwargs: True)

    gqa_cfg = gqa_att(num_heads=8, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16)
    gqa_bidir_cfg = gqa_att(
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        dtype=torch.bfloat16,
        bidirectional_image_spans=True,
    )

    # 1. 注册到带 Callable auto priority 的 GQAAttConfig prefill
    selector.register_attention_backend(
        att_config_cls=GQAAttConfig,
        phase="prefill",
        name="custom_fa",
        backend_classes=_FakePrefillAttentionBackend,
        prepend_auto_priority=True,
    )
    family = selector._REGISTRY[GQAAttConfig]
    assert family.prefill_auto_priority(gqa_cfg)[0] == "custom_fa"
    assert family.prefill_auto_priority(att_config=gqa_bidir_cfg)[0] == "custom_fa"
    selector.validate_backend_overrides(overrides={"gqa.prefill": "custom_fa"})

    args_auto = SimpleNamespace(att_backend={}, mtp_step=0, enable_ep_moe=False)
    selected_auto = selector.BackendSelector(args_auto, build_info=build_info()).select(
        att_config=gqa_cfg,
        phase="prefill",
        microbatch_index=0,
    )
    assert isinstance(selected_auto, _FakePrefillAttentionBackend)

    args_explicit = SimpleNamespace(att_backend={"gqa.prefill": "custom_fa"}, mtp_step=0, enable_ep_moe=False)
    selected_explicit = selector.BackendSelector(args_explicit, build_info=build_info()).select(
        att_config=gqa_cfg,
        phase="prefill",
        microbatch_index=0,
    )
    assert isinstance(selected_explicit, _FakePrefillAttentionBackend)

    # 2. 注册到带 tuple priority + mtp_decode_auto_priority 的 GQAAttConfig decode
    selector.register_attention_backend(
        att_config_cls=GQAAttConfig,
        phase="decode",
        name="custom_decode",
        backend_classes=(_FakeDecodeAttentionBackend,),
        prepend_auto_priority=True,
        prepend_mtp_decode_auto_priority=True,
    )
    args_mtp = SimpleNamespace(att_backend={}, mtp_step=2, enable_ep_moe=False)
    selected_mtp = selector.BackendSelector(args_mtp, build_info=build_info()).select(
        att_config=gqa_cfg,
        phase="decode",
        microbatch_index=0,
    )
    assert isinstance(selected_mtp, _FakeDecodeAttentionBackend)

    # 3. 注册到 mtp_decode_auto_priority=None 的族（IntXKVAttConfig）且去重
    selector.register_attention_backend(
        att_config_cls=IntXKVAttConfig,
        phase="decode",
        name="custom_intx",
        backend_classes=_FakeDecodeAttentionBackend,
        prepend_auto_priority=True,
        prepend_mtp_decode_auto_priority=True,
    )
    intx_family = selector._REGISTRY[IntXKVAttConfig]
    assert intx_family.decode_auto_priority == ("custom_intx", "triton")
    assert intx_family.mtp_decode_auto_priority == ("custom_intx", "triton")

    # 4. 重复注册默认拒绝，显式 replace=True 允许替换
    with pytest.raises(ValueError, match="already registered"):
        selector.register_attention_backend(
            att_config_cls=GQAAttConfig,
            phase="prefill",
            name="custom_fa",
            backend_classes=_FakePrefillAttentionBackend,
        )
    selector.register_attention_backend(
        att_config_cls=GQAAttConfig,
        phase="prefill",
        name="custom_fa",
        backend_classes=_FakePrefillAttentionBackendV2,
        replace=True,
    )
    replaced = selector.BackendSelector(args_explicit, build_info=build_info()).select(
        att_config=gqa_cfg,
        phase="prefill",
        microbatch_index=0,
    )
    assert isinstance(replaced, _FakePrefillAttentionBackendV2)

    # 5. 非法入参校验
    with pytest.raises(ValueError, match="phase must be one of"):
        selector.register_attention_backend(
            att_config_cls=GQAAttConfig,
            phase="invalid",
            name="x",
            backend_classes=_FakePrefillAttentionBackend,
        )
    with pytest.raises(KeyError, match="is not registered"):
        selector.register_attention_backend(
            att_config_cls=object,
            phase="prefill",
            name="x",
            backend_classes=_FakePrefillAttentionBackend,
        )
    with pytest.raises(ValueError, match="cannot be 'auto'"):
        selector.register_attention_backend(
            att_config_cls=GQAAttConfig,
            phase="prefill",
            name="auto",
            backend_classes=_FakePrefillAttentionBackend,
        )
    with pytest.raises(ValueError, match="prepend_mtp_decode_auto_priority"):
        selector.register_attention_backend(
            att_config_cls=GQAAttConfig,
            phase="prefill",
            name="x",
            backend_classes=_FakePrefillAttentionBackend,
            prepend_mtp_decode_auto_priority=True,
        )
    with pytest.raises(ValueError, match="non-empty"):
        selector.register_attention_backend(
            att_config_cls=GQAAttConfig,
            phase="prefill",
            name="x",
            backend_classes=(),
        )
    with pytest.raises(TypeError, match="PrefillAttentionBackend"):
        selector.register_attention_backend(
            att_config_cls=GQAAttConfig,
            phase="prefill",
            name="wrong_base",
            backend_classes=_FakeDecodeAttentionBackend,
        )


def test_cuda_like_capabilities_and_runtime_parse(monkeypatch):
    # 1. 设备不可用时安全返回全 False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    unavail_cuda = CudaBackend()
    assert unavail_cuda.capabilities == DeviceCapabilities(
        supports_bf16=False,
        supports_fp8=False,
        supports_nvfp4=False,
        supports_tma=False,
        supports_graph=False,
        default_pd_trans_mode="nccl",
    )
    unavail_musa = MusaBackend()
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

    # 6. MUSA 能力画像
    musa_caps = MusaBackend().capabilities
    assert musa_caps.supports_bf16 is True
    assert musa_caps.supports_fp8 is False
    assert musa_caps.supports_graph is True

    # 7. _parse 校验
    runtime = _FakeRuntime()
    assert runtime._parse(1) == torch.device("cuda", 1)
    assert runtime._parse("cuda") == torch.device("cuda", 0)
    assert runtime._parse("cuda:2") == torch.device("cuda", 2)
    assert runtime._parse(torch.device("cuda", 3)) == torch.device("cuda", 3)

    with pytest.raises(TypeError, match="Invalid device"):
        runtime._parse(True)
    with pytest.raises(ValueError, match="Expected device type"):
        runtime._parse("cpu")


def test_ascend_backend_placeholder_capabilities_and_runtime(monkeypatch):
    # 未安装 torch_npu 时安全降级，不抛异常
    unavail = AscendBackend()
    assert unavail.name == "ascend"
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


class _FakePrefillAttentionBackend(PrefillAttentionBackend):
    def create_att_metadata(self, infer_state):
        return None

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        return out


class _FakePrefillAttentionBackendV2(_FakePrefillAttentionBackend):
    pass


class _FakeDecodeAttentionBackend(DecodeAttentionBackend):
    def create_att_metadata(self, infer_state):
        return None

    def forward(self, infer_state, att_metadata, att_inputs, out, alloc_func=torch.empty):
        return out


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

    @property
    def device_type(self) -> str:
        return self._device_type

    @property
    def dist_backend(self) -> str:
        return self._dist_backend

    def mem_get_info(self, device) -> tuple[int, int]:
        return (0, 0)

    def get_device_properties(self, device):
        return None

    def device_count(self) -> int:
        return 1

    def is_available(self) -> bool:
        return self._available

    def current_device(self) -> int:
        return 0

    def get_device_name(self, device_id=None) -> str:
        return "fake"

    def set_device(self, device) -> None:
        return None

    def create_stream(self, **kwargs):
        return None

    def stream(self, stream):
        raise NotImplementedError

    def current_stream(self, device_id=None):
        return None

    def create_event(self, **kwargs):
        return None

    def synchronize(self, device=None) -> None:
        return None

    def empty_cache(self) -> None:
        return None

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


class _FakeEntryPoints:
    def __init__(self, entries) -> None:
        self._entries = list(entries)

    def select(self, *, group: str):
        return [entry for entry in self._entries if entry.group == group]


class _FakeEntryPoint:
    def __init__(self, *, name: str, group: str, loader) -> None:
        self.name = name
        self.group = group
        self._loader = loader

    def load(self):
        return self._loader()
