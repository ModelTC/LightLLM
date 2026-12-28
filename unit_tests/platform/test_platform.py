from dataclasses import dataclass
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import lightllm.platform as platform_pkg
from lightllm.platform.base.backend import HardwareBackend
from lightllm.platform.base.graph import HardwareBackendGraph
from lightllm.platform.base.registry import PlatformSpec, get_platform_spec, register_platform
from lightllm.platform.base.runtime import HardwareBackendRuntime
from lightllm.platform.ops.act import ActOps
from lightllm.platform.plugin import configure_plugins
from lightllm.platform.plugin.att import get_att_backend_class, register_att_backend
from lightllm.platform.plugin.loader import is_plugin_registering, load_plugins, plugin_registration
from lightllm.platform.plugin.ops import build_platform_ops, register_ops
from lightllm.server.api_cli import make_argument_parser
from lightllm.server.core.objs.start_args_type import StartArgs


def test_cli_extra_ops_and_att_roundtrip():
    parser = make_argument_parser()
    parsed = parser.parse_args(["--model_dir", "/tmp/dummy", "--extra_ops", "ops_a,ops_b", "--extra_att", "att_a"])
    start_args = StartArgs(**vars(parsed))
    assert start_args.extra_ops == "ops_a,ops_b"
    assert start_args.extra_att == "att_a"


def test_registry_register_get_and_validation(monkeypatch):
    monkeypatch.setattr("lightllm.platform.base.registry.PLATFORMS", {})
    register_platform("fake", "pkg.mod:FakeBackend")
    spec = get_platform_spec("fake")
    assert spec == PlatformSpec(name="fake", backend="pkg.mod:FakeBackend")

    with pytest.raises(ValueError, match="already registered"):
        register_platform("fake", "pkg.mod:OtherBackend")
    with pytest.raises(ValueError, match="module.path:ClassName"):
        register_platform("bad_fmt", "pkg.mod.FakeBackend")
    with pytest.raises(RuntimeError, match="not registered"):
        get_platform_spec("missing")

    # Verify load_backend_cls type, non-class, and platform_name checks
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


def test_register_ops_validation_override_and_fallback(monkeypatch):
    monkeypatch.setattr("lightllm.platform.plugin.ops.OP_IMPLS", {})
    builtin_fn = Mock(name="builtin_silu")
    plugin_fn = Mock(name="plugin_silu")
    second_plugin_fn = Mock(name="second_plugin_silu")

    @dataclass(frozen=True)
    class _NotAGroup:
        # 测试用非 PlatformOps 组
        foo: object

    with pytest.raises(ValueError, match="Unknown ops group"):
        register_ops(group=_NotAGroup, platforms=("fake",), foo=builtin_fn)
    with pytest.raises(ValueError, match="platforms must be non-empty"):
        register_ops(group=ActOps, platforms=(), silu_and_mul=builtin_fn)
    with pytest.raises(ValueError, match="At least one op"):
        register_ops(group=ActOps, platforms=("fake",))
    with pytest.raises(ValueError, match="Unknown op"):
        register_ops(group=ActOps, platforms=("fake",), unknown_op=builtin_fn)

    # Builtin registration
    register_ops(group=ActOps, platforms=("fake",), silu_and_mul=builtin_fn)
    with pytest.raises(ValueError, match="already registered"):
        register_ops(group=ActOps, platforms=("fake",), silu_and_mul=builtin_fn)

    # Plugin overrides builtin, but second plugin raises conflict
    with plugin_registration():
        assert is_plugin_registering() is True
        register_ops(group=ActOps, platforms=("fake",), silu_and_mul=plugin_fn)
        with pytest.raises(ValueError, match="already registered"):
            register_ops(group=ActOps, platforms=("fake",), silu_and_mul=second_plugin_fn)
    assert is_plugin_registering() is False

    ops = build_platform_ops("fake")
    assert ops.act.silu_and_mul is plugin_fn
    with pytest.raises(NotImplementedError, match="norm.rms_norm"):
        ops.norm.rms_norm(x=None, weight=None, eps=1e-6)


def test_register_att_backend_override_and_errors(monkeypatch):
    monkeypatch.setattr("lightllm.platform.plugin.att.ATT_IMPLS", {})

    with pytest.raises(ValueError, match="platforms must be non-empty"):
        register_att_backend(name="demo", category="gqa", kv_type="None", platforms=())

    @register_att_backend(name="demo", category="gqa", kv_type="None", platforms=("fake",))
    class _BuiltinAtt:
        pass

    assert get_att_backend_class(name="demo", category="gqa", kv_type="None", platform="fake") is _BuiltinAtt

    with pytest.raises(ValueError, match="already registered"):

        @register_att_backend(name="demo", category="gqa", kv_type="None", platforms=("fake",))
        class _DupBuiltinAtt:
            pass

    with plugin_registration():

        @register_att_backend(name="demo", category="gqa", kv_type="None", platforms=("fake",))
        class _PluginAtt:
            pass

    assert get_att_backend_class(name="demo", category="gqa", kv_type="None", platform="fake") is _PluginAtt

    with pytest.raises(ValueError, match="not registered"):
        get_att_backend_class(name="missing", category="gqa", kv_type="None", platform="fake")


def test_load_plugins_preserves_cli_order_and_validates_before_side_effects(monkeypatch):
    events: list[str] = []

    def _make_loader(tag: str, modules: list[str]):
        def _load():
            events.append(f"load:{tag}")
            return lambda: {"modules": modules}

        return _load

    # Entry points returned in reverse order relative to CLI to verify deterministic CLI ordering.
    fake_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(name="plugin_b", group="lightllm.ops_plugin", loader=_make_loader("b", ["mod_b", "mod_s"])),
            _FakeEntryPoint(name="plugin_a", group="lightllm.ops_plugin", loader=_make_loader("a", ["mod_a", "mod_s"])),
        ]
    )
    monkeypatch.setattr("lightllm.platform.plugin.loader.entry_points", lambda: fake_eps)

    imported: list[str] = []
    monkeypatch.setattr("lightllm.platform.plugin.loader.importlib.import_module", lambda name: imported.append(name))

    # Missing plugin must raise BEFORE loading any earlier plugin's entry point.
    with pytest.raises(RuntimeError, match="missing_p"):
        load_plugins(
            plugin_kind="ops",
            entry_point_group="lightllm.ops_plugin",
            raw_names="plugin_a,missing_p",
        )
    assert events == []
    assert imported == []

    # Valid CLI list loads strictly in CLI order and deduplicates repeated plugin & module names.
    load_plugins(
        plugin_kind="ops",
        entry_point_group="lightllm.ops_plugin",
        raw_names="plugin_a, plugin_b, plugin_a",
    )
    assert events == ["load:a", "load:b"]
    assert imported == ["mod_a", "mod_s", "mod_b"]


def test_load_plugins_rejects_duplicate_entry_points_and_bad_config(monkeypatch):
    dup_eps = _FakeEntryPoints(
        [
            _FakeEntryPoint(name="dup", group="lightllm.ops_plugin", loader=lambda: (lambda: {"modules": []})),
            _FakeEntryPoint(name="dup", group="lightllm.ops_plugin", loader=lambda: (lambda: {"modules": []})),
        ]
    )
    monkeypatch.setattr("lightllm.platform.plugin.loader.entry_points", lambda: dup_eps)
    with pytest.raises(RuntimeError, match="Duplicate ops plugin"):
        load_plugins(plugin_kind="ops", entry_point_group="lightllm.ops_plugin", raw_names="dup")

    bad_eps = _FakeEntryPoints(
        [_FakeEntryPoint(name="bad", group="lightllm.ops_plugin", loader=lambda: (lambda: ["not-a-mapping"]))]
    )
    monkeypatch.setattr("lightllm.platform.plugin.loader.entry_points", lambda: bad_eps)
    with pytest.raises(TypeError, match="must be a mapping"):
        load_plugins(plugin_kind="ops", entry_point_group="lightllm.ops_plugin", raw_names="bad")


def test_configure_plugins_reads_start_args_directly(monkeypatch):
    calls: list[tuple[str, str, object]] = []
    monkeypatch.setattr(
        "lightllm.platform.plugin.get_env_start_args",
        lambda: SimpleNamespace(extra_ops="ops_1", extra_att="att_1"),
    )

    def _fake_load(*, plugin_kind: str, entry_point_group: str, raw_names):
        assert is_plugin_registering() is True
        calls.append((plugin_kind, entry_point_group, raw_names))

    monkeypatch.setattr("lightllm.platform.plugin.load_plugins", _fake_load)
    configure_plugins()
    assert is_plugin_registering() is False
    assert calls == [
        ("ops", "lightllm.ops_plugin", "ops_1"),
        ("att", "lightllm.att_plugin", "att_1"),
    ]


def test_get_hardware_backend_caches_singleton_and_checks_availability(monkeypatch):
    init_count = 0
    available = True

    class _TestBackend(HardwareBackend):
        platform_name = "test_plat"

        def __init__(self) -> None:
            nonlocal init_count
            init_count += 1
            super().__init__(
                runtime=_FakeRuntime(available=available),
                graph=_FakeGraph(),
                ops=build_platform_ops("test_plat"),
            )

    configure_mock = Mock()
    monkeypatch.setattr(
        target=platform_pkg,
        name="get_env_start_args",
        value=lambda: SimpleNamespace(hardware_platform="test_plat", extra_ops=None, extra_att=None),
    )
    monkeypatch.setattr(
        target=platform_pkg,
        name="get_platform_spec",
        value=lambda name: SimpleNamespace(load_backend_cls=lambda: _TestBackend),
    )
    monkeypatch.setattr(target=platform_pkg, name="configure_plugins", value=configure_mock)

    platform_pkg.get_hardware_backend.cache_clear()
    try:
        available = False
        with pytest.raises(RuntimeError, match="is not available"):
            platform_pkg.get_hardware_backend()
        assert init_count == 1

        available = True
        first = platform_pkg.get_hardware_backend()
        second = platform_pkg.get_hardware_backend()
        assert first is second
        assert init_count == 2
        assert configure_mock.call_count == 2
    finally:
        platform_pkg.get_hardware_backend.cache_clear()


def test_runtime_parse_device():
    runtime = _FakeRuntime()
    assert runtime._parse(1) == torch.device("cuda", 1)
    assert runtime._parse("cuda") == torch.device("cuda", 0)
    assert runtime._parse("cuda:2") == torch.device("cuda", 2)
    assert runtime._parse(torch.device("cuda", 3)) == torch.device("cuda", 3)

    with pytest.raises(TypeError, match="Invalid device"):
        runtime._parse(True)
    with pytest.raises(ValueError, match="Expected device type"):
        runtime._parse("cpu")


class _FakeRuntime(HardwareBackendRuntime):
    def __init__(self, available: bool = True) -> None:
        self._available = available

    @property
    def device_type(self) -> str:
        return "cuda"

    @property
    def dist_backend(self) -> str:
        return "nccl"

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
