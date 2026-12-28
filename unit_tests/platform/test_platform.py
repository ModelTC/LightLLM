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
from lightllm.platform import plugin as plugin_mod
from lightllm.platform.backend import (
    DeviceCapabilities,
    HardwareBackend,
    HardwareBackendGraph,
    HardwareBackendRuntime,
)
from lightllm.platform.backends.ascend import AscendBackend
from lightllm.platform.backends.cuda_like import CudaBackend, MusaBackend
from lightllm.platform.ops import (
    OpDispatcher,
    OpRegistry,
    get_op_registry,
    override_op,
    platform_op,
)
from lightllm.platform.plugin import (
    discover_platform_plugins,
    load_extra_plugins,
    load_platform_plugin,
)
from lightllm.platform.registry import (
    PlatformRegistry,
    PlatformSpec,
    get_platform_registry,
    register_platform,
)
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


def test_registry_register_get_list_and_validation(monkeypatch):
    # 直接实例化独立的 PlatformRegistry，无需 monkeypatch 全局状态
    registry = PlatformRegistry()
    assert registry.list_names() == ()
    assert registry.has(name="fake") is False

    registry.register(name="fake", backend="pkg.mod:FakeBackend")
    assert registry.has(name="fake") is True
    assert registry.list_names() == ("fake",)
    spec = registry.get(name="fake")
    assert spec == PlatformSpec(name="fake", backend="pkg.mod:FakeBackend")

    with pytest.raises(ValueError, match="already registered"):
        registry.register(name="fake", backend="pkg.mod:OtherBackend")
    with pytest.raises(ValueError, match="module.path:ClassName"):
        registry.register(name="bad_fmt", backend="pkg.mod.FakeBackend")
    with pytest.raises(RuntimeError, match="not registered"):
        registry.get(name="missing")

    # 验证默认注册表内置包含 cuda 与 musa
    get_platform_registry.cache_clear()
    try:
        assert get_platform_registry().list_names() == ("cuda", "musa")
    finally:
        get_platform_registry.cache_clear()

    mod = types.ModuleType("_test_platform_reg_mod")

    class _NotBackend:
        pass

    class _WrongNameBackend(HardwareBackend):
        platform_name = "other"

    mod.NotBackend = _NotBackend
    mod.NotClass = object()
    mod.WrongNameBackend = _WrongNameBackend
    monkeypatch.setitem(dic=sys.modules, name="_test_platform_reg_mod", value=mod)

    with pytest.raises(TypeError, match="HardwareBackend subclass"):
        PlatformSpec(name="fake", backend="_test_platform_reg_mod:NotBackend").load_backend_cls()
    with pytest.raises(TypeError, match="HardwareBackend subclass"):
        PlatformSpec(name="fake", backend="_test_platform_reg_mod:NotClass").load_backend_cls()
    with pytest.raises(ValueError, match="does not match"):
        PlatformSpec(name="fake", backend="_test_platform_reg_mod:WrongNameBackend").load_backend_cls()


def test_op_registry_dispatch_import_order_and_override_precedence():
    # 直接实例化独立的 OpRegistry，完全隔离且不依赖全局状态
    ops = OpRegistry()

    with pytest.raises(ValueError, match="non-empty"):
        ops.platform_op(name="  ")
    with pytest.raises(ValueError, match="default_platforms"):
        ops.platform_op(name="test.bad_default", default_platforms=())
    with pytest.raises(ValueError, match="platforms must be non-empty"):
        ops.override_op(name="test.bad_override", platforms=())

    @ops.platform_op(name="test.rms_norm", default_platforms=("cuda", "musa"))
    def rms_norm(x: int) -> str:
        return f"default_norm:{x}"

    @ops.platform_op(name="test.cross_platform")
    def cross_platform(x: int) -> str:
        return f"torch_cross:{x}"

    # 兼容类似 Triton Autotuner 这类缺少 __name__/__qualname__ 的可调用对象
    wrapped_callable = ops.platform_op(name="test.autotuned", default_platforms=("cuda",))(_CallableWithoutName())
    assert isinstance(wrapped_callable, OpDispatcher)
    assert wrapped_callable(3) == "callable:3"

    # 重复声明同名算子必须报错
    with pytest.raises(ValueError, match="already defined"):

        @ops.platform_op(name="test.rms_norm")
        def _dup_rms_norm(x: int) -> str:
            return str(x)

    # 激活前走默认实现
    assert ops.active_platform is None
    assert rms_norm(1) == "default_norm:1"
    assert cross_platform(2) == "torch_cross:2"
    assert ops.get_dispatcher(name="test.rms_norm") is rms_norm
    with pytest.raises(KeyError, match="not defined"):
        ops.get_dispatcher(name="test.nonexistent")

    # 平台插件覆盖（装饰器与直接传 fn 两种方式）
    @ops.override_op(name="test.rms_norm", platforms=("ascend",))
    def ascend_rms_norm(x: int) -> str:
        return f"ascend_norm:{x}"

    def ascend_lazy(x: int) -> str:
        return f"ascend_lazy:{x}"

    ops.override_op(name="test.lazy_op", platforms=("ascend",), fn=ascend_lazy)

    # 同层级重复覆盖必须报错，且多平台部分写入必须原子回滚
    with pytest.raises(ValueError, match="already registered"):
        ops.override_op(name="test.rms_norm", platforms=("rocm", "ascend"), fn=lambda x: f"dup:{x}")
    assert ops.has_override(platform="rocm", name="test.rms_norm") is False

    # 扩展插件层允许覆盖平台插件层，但禁止同为扩展插件层重复覆盖
    with ops.extra_plugin_scope():
        assert ops.is_extra_plugin_registering() is True
        ops.override_op(name="test.rms_norm", platforms=("ascend",), fn=lambda x: f"extra_norm:{x}")
        with pytest.raises(ValueError, match="already registered"):
            ops.override_op(name="test.rms_norm", platforms=("ascend",), fn=lambda x: f"extra_norm2:{x}")
    assert ops.is_extra_plugin_registering() is False

    # 激活 ascend：已覆盖的直调覆盖函数，仅 cuda 默认实现的抛 NotImplementedError，跨平台默认保留
    ops.activate(platform="ascend")
    assert ops.active_platform == "ascend"
    assert rms_norm(5) == "extra_norm:5"
    assert cross_platform(5) == "torch_cross:5"
    with pytest.raises(NotImplementedError, match="test.autotuned"):
        wrapped_callable(5)

    # 导入顺序无关：activate 之后才导入声明的 @platform_op 也必须立即绑定到已注册的 ascend 覆盖
    @ops.platform_op(name="test.lazy_op", default_platforms=("cuda",))
    def lazy_op(x: int) -> str:
        return f"default_lazy:{x}"

    assert lazy_op(7) == "ascend_lazy:7"

    @ops.platform_op(name="test.lazy_missing", default_platforms=("cuda",))
    def lazy_missing(x: int) -> str:
        return f"default_missing:{x}"

    with pytest.raises(NotImplementedError, match="test.lazy_missing"):
        lazy_missing(7)

    # activate 之后晚注册的 override_op 也必须立即刷新已存在的分派器
    ops.override_op(name="test.lazy_missing", platforms=("ascend",), fn=lambda x: f"late_ascend:{x}")
    assert lazy_missing(7) == "late_ascend:7"

    # 切回 cuda 恢复默认实现
    ops.activate(platform="cuda")
    assert rms_norm(9) == "default_norm:9"
    assert wrapped_callable(9) == "callable:9"


def test_load_platform_plugin_declarative_imperative_and_errors(monkeypatch):
    imported: list[str] = []
    monkeypatch.setattr(
        target=plugin_mod,
        name="importlib",
        value=SimpleNamespace(import_module=lambda name: imported.append(name)),
    )

    def _declarative_entry():
        return {
            "backend": "fake_ascend.backend:AscendBackend",
            "modules": ["fake_ascend.ops", "fake_ascend.ops", "fake_ascend.att"],
        }

    def _imperative_entry():
        register_platform(name="rocm", backend="fake_rocm.backend:RocmBackend")
        return None

    def _forgot_register_entry():
        return None

    fake_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(name="ascend", group="lightllm.platform_plugins", loader=lambda: _declarative_entry),
            _FakeEntryPoint(name="rocm", group="lightllm.platform_plugins", loader=lambda: _imperative_entry),
            _FakeEntryPoint(name="broken", group="lightllm.platform_plugins", loader=lambda: _forgot_register_entry),
            _FakeEntryPoint(name="bad_type", group="lightllm.platform_plugins", loader=lambda: (lambda: [1, 2])),
            _FakeEntryPoint(name="dup", group="lightllm.platform_plugins", loader=lambda: (lambda: None)),
            _FakeEntryPoint(name="dup", group="lightllm.platform_plugins", loader=lambda: (lambda: None)),
        ]
    )
    monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: fake_eps)

    get_platform_registry.cache_clear()
    try:
        # 仅发现元数据，不触发模块导入
        discovered = discover_platform_plugins()
        assert set(discovered.keys()) == {"ascend", "rocm", "broken", "bad_type", "dup"}
        assert imported == []

        # 声明式加载（注入独立 PlatformRegistry）
        isolated_registry = PlatformRegistry()
        load_platform_plugin(platform_name="ascend", registry=isolated_registry)
        assert isolated_registry.get(name="ascend") == PlatformSpec(
            name="ascend",
            backend="fake_ascend.backend:AscendBackend",
        )
        assert imported == ["fake_ascend.ops", "fake_ascend.att"]

        # 命令式加载（通过默认注册表）
        load_platform_plugin(platform_name="rocm")
        assert get_platform_registry().get(name="rocm") == PlatformSpec(
            name="rocm",
            backend="fake_rocm.backend:RocmBackend",
        )

        # 各类异常路径
        with pytest.raises(RuntimeError, match="did not register platform"):
            load_platform_plugin(platform_name="broken", registry=isolated_registry)
        with pytest.raises(TypeError, match="must return a mapping or None"):
            load_platform_plugin(platform_name="bad_type", registry=isolated_registry)
        with pytest.raises(RuntimeError, match="Duplicate platform plugin"):
            load_platform_plugin(platform_name="dup", registry=isolated_registry)
        with pytest.raises(RuntimeError, match="installed platform plugins"):
            load_platform_plugin(platform_name="missing_hw", registry=isolated_registry)
    finally:
        get_platform_registry.cache_clear()


def test_load_extra_plugins_order_validation_and_errors(monkeypatch):
    events: list[str] = []
    op_registry = OpRegistry()

    def _make_loader(tag: str, result):
        def _load():
            assert op_registry.is_extra_plugin_registering() is True
            events.append(f"load:{tag}")
            return lambda: result

        return _load

    # 故意以与 CLI 相反顺序返回 entry_points，验证加载严格遵守 CLI 顺序
    fake_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(
                name="plugin_b",
                group="lightllm.extra_plugins",
                loader=_make_loader("b", {"modules": ["mod_b", "mod_shared"]}),
            ),
            _FakeEntryPoint(
                name="plugin_a",
                group="lightllm.extra_plugins",
                loader=_make_loader("a", {"modules": ["mod_a", "mod_shared"]}),
            ),
            _FakeEntryPoint(
                name="plugin_imperative",
                group="lightllm.extra_plugins",
                loader=_make_loader("imp", None),
            ),
        ]
    )
    monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: fake_eps)

    imported: list[str] = []
    monkeypatch.setattr(
        target=plugin_mod,
        name="importlib",
        value=SimpleNamespace(import_module=lambda name: imported.append(name)),
    )

    # 缺少插件时必须在加载任何前序插件之前直接报错
    with pytest.raises(RuntimeError, match="missing_p"):
        load_extra_plugins(raw_names="plugin_a,missing_p", op_registry=op_registry)
    assert events == []
    assert imported == []
    assert op_registry.is_extra_plugin_registering() is False

    # 合法 CLI 列表严格按 CLI 顺序加载并去重，且自动处于 extra_plugin_scope 中
    load_extra_plugins(raw_names="plugin_a, plugin_b, plugin_imperative, plugin_a", op_registry=op_registry)
    assert events == ["load:a", "load:b", "load:imp"]
    assert imported == ["mod_a", "mod_shared", "mod_b"]
    assert op_registry.is_extra_plugin_registering() is False

    dup_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(name="dup", group="lightllm.extra_plugins", loader=lambda: (lambda: None)),
            _FakeEntryPoint(name="dup", group="lightllm.extra_plugins", loader=lambda: (lambda: None)),
        ]
    )
    monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: dup_eps)
    with pytest.raises(RuntimeError, match="Duplicate extra plugin"):
        load_extra_plugins(raw_names="dup", op_registry=op_registry)

    bad_eps = _FakeEntryPoints(
        [_FakeEntryPoint(name="bad", group="lightllm.extra_plugins", loader=lambda: (lambda: ["bad"]))]
    )
    monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: bad_eps)
    with pytest.raises(TypeError, match="must be a mapping or None"):
        load_extra_plugins(raw_names="bad", op_registry=op_registry)


def test_get_hardware_backend_end_to_end_external_platform_and_extra_plugin(monkeypatch):
    monkeypatch.setattr(target=selector, name="_REGISTRY", value=dict(selector._REGISTRY))
    monkeypatch.setattr(target=selector, name="runtime_is_available", value=lambda **kwargs: True)

    init_count = 0
    available = False

    get_platform_registry.cache_clear()
    get_op_registry.cache_clear()
    platform_pkg.get_hardware_backend.cache_clear()
    try:

        @platform_op(name="test.e2e_norm", default_platforms=("cuda",))
        def e2e_norm(x: int) -> str:
            return f"cuda_norm:{x}"

        @platform_op(name="test.e2e_act", default_platforms=("cuda",))
        def e2e_act(x: int) -> str:
            return f"cuda_act:{x}"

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

        def _register_ascend_platform():
            override_op(name="test.e2e_norm", platforms=("ascend",), fn=lambda x: f"ascend_norm:{x}")
            override_op(name="test.e2e_act", platforms=("ascend",), fn=lambda x: f"ascend_act:{x}")
            selector.register_attention_backend(
                att_config_cls=GQAAttConfig,
                phase="prefill",
                name="ascend_fa",
                backend_classes=_FakePrefillAttentionBackend,
                prepend_auto_priority=True,
            )
            return {"backend": "_test_e2e_ascend_backend:AscendBackend"}

        def _register_fast_extra():
            override_op(name="test.e2e_act", platforms=("ascend",), fn=lambda x: f"fast_ascend_act:{x}")
            return None

        fake_eps = _FakeEntryPoints(
            [
                _FakeEntryPoint(
                    name="ascend",
                    group="lightllm.platform_plugins",
                    loader=lambda: _register_ascend_platform,
                ),
                _FakeEntryPoint(
                    name="ascend_fast",
                    group="lightllm.extra_plugins",
                    loader=lambda: _register_fast_extra,
                ),
            ]
        )
        monkeypatch.setattr(target=plugin_mod, name="entry_points", value=lambda: fake_eps)
        monkeypatch.setattr(
            target=platform_pkg,
            name="get_env_start_args",
            value=lambda: SimpleNamespace(hardware_platform="ascend", extra_plugins="ascend_fast"),
        )

        # 硬件不可用时快速失败且不被 lru_cache 缓存，且不会触发 --extra_plugins 加载
        with pytest.raises(RuntimeError, match="is not available"):
            platform_pkg.get_hardware_backend()
        assert init_count == 1
        assert get_op_registry().has_override(platform="ascend", name="test.e2e_act") is True
        assert get_op_registry().is_extra_plugin_override(platform="ascend", name="test.e2e_act") is False

        # 第二次恢复可用后（平台已注册不再重复加载平台插件），加载 extra_plugins 并缓存单例
        available = True

        first = platform_pkg.get_hardware_backend()
        second = platform_pkg.get_hardware_backend()
        assert first is second
        assert init_count == 2
        assert first.name == "ascend"
        assert first.runtime.device_type == "npu"
        assert first.runtime.dist_backend == "hccl"
        assert first.capabilities.default_pd_trans_mode == "hccl"

        # 验证三层算子覆盖生效：norm 走平台插件，act 被 --extra_plugins 覆盖
        assert e2e_norm(4) == "ascend_norm:4"
        assert e2e_act(4) == "fast_ascend_act:4"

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
        get_platform_registry.cache_clear()
        get_op_registry.cache_clear()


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


class _CallableWithoutName:
    def __call__(self, x: int) -> str:
        return f"callable:{x}"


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
