"""Model initialization selects layer implementations and builds each group's attention state once per batch."""

import json
from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend import selector
from lightllm.common.attention.backend.backend import (
    DecodeAttentionBackend,
    PrefillAttentionBackend,
)
from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig
from lightllm.common.attention.backend import manager as attention_backend_manager
from lightllm.common.attention.backend.manager import (
    AttentionBackendManager,
    LayerAttentionConfig,
)
from lightllm.common.attention.backend.backends.gqa import gqa_has_q_scale, gqa_kv_quant_fields
from lightllm.common.basemodel.infer_struct import InferStateInfo
from unit_tests.common.attention.backends.attention_runner import init_backend
from unit_tests.common.attention.build_info import build_info


def attention_backends(prefill: str, decode: str | None = None, *, linear: str | None = None) -> dict[str, str]:
    decode_name = prefill if decode is None else decode
    offered: dict[str, set[str]] = {}
    for family in selector.get_platform_registry().values():
        for phase, implementations in family.backend_paths.items():
            offered.setdefault(f"{family.name}.{phase}", set()).update(implementations)
    names = {}
    for family_name in {family.name for family in selector.get_platform_registry().values()} - {"gdn", "kda"}:
        for phase, name in (("prefill", prefill), ("decode", decode_name)):
            key = f"{family_name}.{phase}"
            if name in offered.get(key, ()):
                names[key] = name
    if linear is not None:
        for family_name in ("gdn", "kda"):
            for phase in ("prefill", "decode"):
                key = f"{family_name}.{phase}"
                if linear in offered.get(key, ()):
                    names[key] = linear
    return names


def start_args(**overrides):
    args = dict(
        att_backend=attention_backends(prefill="triton"),
        hardware_platform="cuda",
        mtp_step=0,
        enable_ep_moe=False,
        page_size=16,
        flashinfer_workspace_size=64,
        running_max_req_size=8,
        enable_tpsp_mix_mode=False,
        enable_decode_microbatch_overlap=False,
        diverse_mode=False,
        llm_kv_type="None",
        llm_kv_quant_group_size=8,
        kv_quant_calibration_config_path=None,
        ssm_state_mode="native",
        linear_att_ssm_data_type="float32",
    )
    return SimpleNamespace(**{**args, **overrides})


def fake_model(**args):
    return SimpleNamespace(
        args=start_args(**args),
        max_seq_length=1024,
        graph_max_batch_size=4,
        graph_max_len_in_batch=1024,
        tp_world_size_=1,
        is_mtp_draft_model=False,
        mtp_manager=SimpleNamespace(
            get_decode_draft_step=lambda _: 0,
            get_decode_tokens_per_request=lambda is_draft: 1,
        ),
        att_state_role="main",
        att_state_manager=SimpleNamespace(
            get_full_attention_states=lambda role: (object(),),
            get_bounded_attention_states=lambda role: (),
        ),
        layers_infer=[],
    )


class ConfigLayer:
    def __init__(self, layer_num, config):
        self.layer_num_, self.config = layer_num, config

    def attention_config(self, model):
        return self.config


def register_model(model, manager=None):
    """Register the model's layers in a new manager, or in the given manager shared with other roles."""
    model.attention_backend_manager = manager or AttentionBackendManager()
    model.attention_backend_manager.register_backends(model)
    return model.attention_backend_manager


def register_layers(model, *configs):
    """Register one layer per LayerAttentionConfig and return each layer's (prefill, decode) backends."""
    model.layers_infer = [ConfigLayer(i, config) for i, config in enumerate(configs)]
    return layer_backends(register_model(model), model.att_state_role, range(len(configs)))


def layer_backends(manager, role, layer_ids):
    return [tuple(manager._layer_backends.get((role, phase, 0, i)) for phase in selector.PHASES) for i in layer_ids]


def backend_types(model, phase):
    groups = model.attention_backend_manager.group_backends[model.att_state_role][phase]
    if not groups:
        return ()
    return tuple(type(backend) for backend in groups[0].values())


def gqa(**fields):
    from unit_tests.common.attention.build_info import gqa_att

    return gqa_att(
        **{
            "num_heads": 8,
            "num_kv_heads": 2,
            "head_dim": 64,
            "dtype": torch.bfloat16,
            **fields,
        }
    )


def test_different_att_configs_build_separate_metadata(monkeypatch):
    model = fake_model()
    sliding_config = gqa(sliding_window=(511, 0))
    full_config = LayerAttentionConfig(gqa(head_dim=128), gqa(head_dim=128))
    sliding, full, again = register_layers(
        model,
        LayerAttentionConfig(sliding_config, sliding_config),
        full_config,
        full_config,
    )
    assert full == again
    prepared_by = []

    def record(backend):
        original = backend.create_att_metadata

        def recorded(infer_state, backend=backend, original=original):
            prepared_by.append(backend)
            return original(infer_state)

        monkeypatch.setattr(backend, "create_att_metadata", recorded)

    for backend in (*sliding, *full):
        record(backend)
    model.attention_backend_manager.finish_backend_registration()
    model.attention_backend_manager.init_shared_workspace()
    for is_prefill, representative, other in zip((True, False), sliding, full):
        assert representative is not other
        state = step(is_prefill)
        (state.att_metadata,) = model.attention_backend_manager.create_att_metadata((state,))
        assert set(state.att_metadata) == {representative.att_config, other.att_config}
        assert state.att_metadata[representative.att_config] is not state.att_metadata[other.att_config]
    assert prepared_by == [sliding[0], full[0], sliding[1], full[1]]


@pytest.mark.parametrize("prefill", [True, False])
def test_layer_attention_state_belongs_to_its_microbatch(prefill):
    model = fake_model(
        enable_prefill_microbatch_overlap=prefill,
        enable_decode_microbatch_overlap=not prefill,
    )
    (layer,) = register_layers(model, LayerAttentionConfig(gqa(), gqa()))
    backend = layer[0 if prefill else 1]
    model.attention_backend_manager.finish_backend_registration()
    model.attention_backend_manager.init_shared_workspace()
    first = step(prefill)
    (first.att_metadata,) = model.attention_backend_manager.create_att_metadata((first,))
    second = step(prefill)
    second.microbatch_index = 1
    (second.att_metadata,) = model.attention_backend_manager.create_att_metadata((second,))
    state = first.att_metadata[backend.att_config]
    assert state is not second.att_metadata[backend.att_config]
    assert state.b_req_idx is first.b_req_idx
    assert second.att_metadata[backend.att_config].b_req_idx is second.b_req_idx


@pytest.mark.usefixtures("runtime_start_args")
def test_flashinfer_layers_with_different_head_dims_form_separate_groups():
    model = fake_model(att_backend=attention_backends(prefill="flashinfer"))
    register_layers(
        model,
        LayerAttentionConfig(gqa(), gqa()),
        LayerAttentionConfig(gqa(head_dim=128), gqa(head_dim=128)),
    )
    assert all(len(backend_types(model, phase)) == 2 for phase in selector.PHASES)


@pytest.mark.parametrize("backend", ["flashinfer", "fa3", "triton"])
def test_mla_layers_with_different_scales_form_separate_groups(backend):
    from lightllm.common.attention.backend.backends.mla import (
        MLADecodeAttConfig,
        MLAPrefillAttConfig,
    )

    def mla(scale):
        common = dict(num_heads=16, qk_rope_head_dim=64, softmax_scale=scale, dtype=torch.bfloat16)
        return (
            MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **common),
            MLADecodeAttConfig(kv_lora_rank=512, **common),
        )

    model = fake_model(att_backend=attention_backends(prefill=backend))
    register_layers(model, *(LayerAttentionConfig(*mla(scale)) for scale in (0.1, 0.1, 0.2)))
    assert all(len(backend_types(model, phase)) == 2 for phase in selector.PHASES)


def test_sparse_mla_metadata_follow_the_layer_selection():
    from lightllm.common.attention.backend.backends.sparse_mla.nope import NopeSparseMLAAttConfig
    from lightllm.common.attention.backend.backends.sparse_mla.nope.fa3_decode import NopeFA3SparseMLADecodeBackend
    from lightllm.common.attention.backend.backends.sparse_mla.nope.flashmla_decode import NopeFP8SparseMLADecodeBackend

    def config(**fields):
        fields = {
            "num_heads": 64,
            "kv_lora_rank": 512,
            "softmax_scale": 0.1,
            **fields,
        }
        return NopeSparseMLAAttConfig(dtype=torch.bfloat16, **fields)

    with pytest.raises(NotImplementedError, match="topk"):
        NopeFA3SparseMLADecodeBackend.check_att_config_supported("main", config(), build_info())
    # 2048 pooled entries plus at most three kpool remainder entries bound the direct decode window.
    fp8 = dict(kv_cache_format="fp8_group64_e8m0", topk=2048)
    assert (
        NopeFP8SparseMLADecodeBackend(
            role="main",
            att_config=config(kpool=4, **fp8),
            build_info=build_info(),
            microbatch_index=0,
        ).direct_decode_topk_bound
        == 2051
    )
    assert (
        NopeFP8SparseMLADecodeBackend(
            role="main",
            att_config=config(kpool=1, **fp8),
            build_info=build_info(),
            microbatch_index=0,
        ).direct_decode_topk_bound
        is None
    )


def test_layer_family_selects_its_command_line_argument():
    from lightllm.common.attention.backend.backends.gdn import NativeGDNAttConfig

    model = fake_model(att_backend={"gqa.prefill": "fa3", "gdn.prefill": "flashqla"})

    def chosen(phase, att_config):
        family = selector.get_platform_registry()[type(att_config)]
        return model.args.att_backend.get(f"{family.name}.{phase}", "auto")

    assert chosen("prefill", gqa()) == "fa3"
    linear = NativeGDNAttConfig(2, 4, 64, 64, 4, "silu", torch.bfloat16)
    assert chosen("prefill", linear) == "flashqla"
    assert chosen("decode", linear) == "auto"


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("prefill_kernel", ["triton", "flashkda", "auto"])
def test_kda_prefill_metadata_follows_the_att_config(replay, prefill_kernel):
    from lightllm.common.attention.backend.backends.kda import NativeKDAAttConfig, ReplayKDAAttConfig
    from lightllm.common.attention.backend.backends.kda.native.flashkda_prefill import FlashKDAPrefillBackend
    from lightllm.common.attention.backend.backends.kda.replay.flashkda_prefill import ReplayFlashKDAPrefillBackend
    from lightllm.common.attention.backend.backends.kda.native.triton_prefill import KDAPrefillBackend
    from lightllm.common.attention.backend.backends.kda.replay.triton_prefill import ReplayKDAPrefillBackend

    config_cls = ReplayKDAAttConfig if replay else NativeKDAAttConfig
    config = config_cls(
        num_heads=4,
        head_dim=128,
        conv_kernel_size=4,
        gate_lower_bound=-5.0,
        dtype=torch.bfloat16,
        state_draft_capacity=2,
        ssm_dtype=torch.bfloat16,
    )
    if prefill_kernel == "triton":
        backend = ReplayKDAPrefillBackend if replay else KDAPrefillBackend
    else:
        backend = ReplayFlashKDAPrefillBackend if replay else FlashKDAPrefillBackend
    backend = init_backend(backend, config)
    req = torch.tensor([0, 1, 2])
    att_metadata = backend.create_att_metadata(
        SimpleNamespace(
            b_req_idx=req,
            b1_cu_q_seq_len=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            b_ready_cache_len=torch.zeros(3, dtype=torch.int32),
            max_q_seq_len=1,
        )
    )
    assert att_metadata.b_ssm_buffer_idx.tolist() == (req * (1 if replay else 3)).tolist()


class FakeAttMetadata(SimpleNamespace):
    pass


class FakeConfig(SimpleNamespace):
    def __hash__(self):
        return hash(tuple(sorted(vars(self).items())))


created = []


def fake_backend(backend_name, *, sync=False):
    base = PrefillAttentionBackend if backend_name.endswith("prefill") else DecodeAttentionBackend

    class Backend(base):
        # --- 构造函数 ---
        def __init__(self, role: str, microbatch_index: int, att_config, build_info):
            super().__init__(
                role=role,
                microbatch_index=microbatch_index,
                att_config=att_config,
                build_info=build_info,
            )
            created.append((backend_name, self.att_config.key))
            self.prepared_batches = []

        # --- 属性 ---
        @property
        def requires_cpu_cache_sync(self) -> bool:
            return sync

        # --- 功能函数 ---
        def create_att_metadata(self, infer_state):
            self.prepared_batches.append(infer_state)
            return FakeAttMetadata(backend=backend_name, batch=infer_state)

        def forward(self, infer_state, att_metadata, att_inputs, *, out, alloc_func=torch.empty):
            return out

    return Backend


FakePrefill = fake_backend("fake_prefill")
FakeDecode = fake_backend("fake_decode", sync=True)


def test_concrete_backend_records_its_role():
    class Ready(PrefillAttentionBackend):
        # --- 功能函数 ---
        def create_att_metadata(self, infer_state):
            return None

        def forward(self, infer_state, att_metadata, att_inputs, *, out, alloc_func=torch.empty):
            return out

    backend = Ready(role="main", att_config=object(), build_info=build_info(), microbatch_index=0)
    assert isinstance(backend, PrefillAttentionBackend)
    assert backend.role == "main"
    assert backend.requires_cpu_cache_sync is False


@pytest.fixture
def model_with_fake_backends(monkeypatch):
    created.clear()
    backend_paths = {
        "prefill": {"fake": (FakePrefill,)},
        "decode": {"fake": (FakeDecode,)},
    }
    monkeypatch.setitem(
        selector.get_platform_registry(),
        FakeConfig,
        selector.Family(
            name="fake",
            backend_paths=backend_paths,
            prefill_auto_priority=("fake",),
            decode_auto_priority=("fake",),
        ),
    )
    return fake_model(att_backend={"fake.prefill": "fake", "fake.decode": "fake"})


def step(prefill: bool, batch_size: int = 2) -> InferStateInfo:
    state = InferStateInfo()
    state.is_prefill = prefill
    state.batch_size, state.total_token_num, state.max_kv_seq_len = (
        batch_size,
        4 * batch_size,
        4,
    )
    state.b_req_idx = torch.arange(batch_size, dtype=torch.int32)
    state.b_seq_len = torch.full((batch_size,), 4, dtype=torch.int32)
    state.req_manager = SimpleNamespace(req_to_token_indexs=torch.zeros(batch_size, 8, dtype=torch.int32))
    return state


def test_runtime_initializes_once_per_group_and_phase(model_with_fake_backends):
    model = model_with_fake_backends
    model.args.enable_decode_microbatch_overlap = True
    (first_prefill, first_decode), (second_prefill, second_decode) = register_layers(
        model,
        LayerAttentionConfig(FakeConfig(key=1), FakeConfig(key=1)),
        LayerAttentionConfig(FakeConfig(key=2), FakeConfig(key=1, other=2)),
    )
    # Decode overlap registers a second instance of each decode config. Prefill stays one.
    assert sorted(created) == [
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_prefill", 1),
        ("fake_prefill", 2),
    ]

    model.attention_backend_manager.finish_backend_registration()
    model.attention_backend_manager.init_shared_workspace()
    prefill = step(prefill=True)
    (prefill.att_metadata,) = model.attention_backend_manager.create_att_metadata((prefill,))
    # Building one phase does not construct the other phase again.
    assert sorted(created) == [
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_prefill", 1),
        ("fake_prefill", 2),
    ]
    assert set(prefill.att_metadata) == {
        first_prefill.att_config,
        second_prefill.att_config,
    }
    assert prefill.att_metadata[first_prefill.att_config] is not prefill.att_metadata[second_prefill.att_config]
    # Every group's backend saw the same batch, built once for the step.
    batches = {id(args.batch) for args in prefill.att_metadata.values()}
    assert len(batches) == 1

    decode = step(prefill=False)
    (decode.att_metadata,) = model.attention_backend_manager.create_att_metadata((decode,))
    first_metadata = decode.att_metadata[first_decode.att_config]
    assert first_decode is not second_decode
    assert first_metadata is not decode.att_metadata[second_decode.att_config]
    overlap = step(prefill=False, batch_size=3)
    overlap.microbatch_index = 1
    (overlap.att_metadata,) = model.attention_backend_manager.create_att_metadata((overlap,))
    assert overlap.att_metadata[first_decode.att_config] is not overlap.att_metadata[second_decode.att_config]
    assert overlap.att_metadata[first_decode.att_config].batch.microbatch_index == 1
    assert decode.att_metadata[first_decode.att_config] is first_metadata
    assert first_metadata.batch.batch_size == 2
    assert sorted(created) == [
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_decode", 1),
        ("fake_prefill", 1),
        ("fake_prefill", 2),
    ]
    assert model.attention_backend_manager.requires_cpu_cache_sync


def test_decode_only_layers_build_no_prefill_att_state(model_with_fake_backends):
    model = model_with_fake_backends
    ((prefill_backend, decode_backend),) = register_layers(model, LayerAttentionConfig(None, FakeConfig(key=1)))
    assert prefill_backend is None
    assert backend_types(model, "prefill") == () and backend_types(model, "decode") == (FakeDecode,)

    assert created == [("fake_decode", 1)]

    model.attention_backend_manager.finish_backend_registration()
    model.attention_backend_manager.init_shared_workspace()
    prefill = step(prefill=True)
    (prefill.att_metadata,) = model.attention_backend_manager.create_att_metadata((prefill,))
    assert prefill.att_metadata == {} and created == [("fake_decode", 1)]

    decode = step(prefill=False)
    (decode.att_metadata,) = model.attention_backend_manager.create_att_metadata((decode,))
    assert set(decode.att_metadata) == {decode_backend.att_config} and created == [("fake_decode", 1)]


def test_identical_configs_share_one_backend():
    model = fake_model()
    config = gqa()
    first, second = register_layers(
        model,
        LayerAttentionConfig(config, config),
        LayerAttentionConfig(config, config),
    )
    assert first == second
    for phase in selector.PHASES:
        assert [backend.__name__ for backend in backend_types(model, phase)] == [f"TritonGQA{phase.title()}Backend"]


def test_overlap_registers_one_backend_per_microbatch():
    config = LayerAttentionConfig(gqa(), gqa())
    main = fake_model(enable_decode_microbatch_overlap=True)
    register_layers(main, config)
    manager = main.attention_backend_manager
    draft = fake_model(enable_decode_microbatch_overlap=True)
    draft.att_state_role, draft.is_mtp_draft_model = "draft0", True
    draft.layers_infer = [ConfigLayer(0, config)]
    register_model(draft, manager)
    manager.finish_backend_registration()
    decode0 = manager.get_backend("main", "decode", 0, microbatch_index=0)
    decode1 = manager.get_backend("main", "decode", 0, microbatch_index=1)
    assert decode0 is not decode1
    assert (decode0.microbatch_index, decode1.microbatch_index) == (0, 1)
    assert decode0.att_config == decode1.att_config
    assert manager.get_backend("main", "prefill", 0, microbatch_index=0).microbatch_index == 0
    with pytest.raises(KeyError):
        manager.get_backend("main", "prefill", 0, microbatch_index=1)

    draft0 = manager.get_backend("draft0", "decode", 0, microbatch_index=0)
    draft1 = manager.get_backend("draft0", "decode", 0, microbatch_index=1)
    assert draft0 is not draft1 and draft0 is not decode0 and draft1 is not decode1
    assert (draft0.microbatch_index, draft1.microbatch_index) == (0, 1)


def test_models_without_layers_build_no_att_state(model_with_fake_backends):
    state = step(prefill=True)
    manager = register_model(model_with_fake_backends)
    manager.finish_backend_registration()
    (state.att_metadata,) = manager.create_att_metadata((state,))
    assert state.att_metadata == {}


def test_roles_share_the_manager_but_not_backend_instances():
    config = LayerAttentionConfig(gqa(), gqa())
    main = fake_model()
    ((main_prefill, main_decode),) = register_layers(main, config)
    draft = fake_model()
    draft.att_state_role, draft.is_mtp_draft_model = "draft0", True
    draft.layers_infer = [ConfigLayer(0, config)]
    manager = register_model(draft, main.attention_backend_manager)
    ((draft_prefill, draft_decode),) = layer_backends(manager, "draft0", [0])
    # Each instance keeps its own role's cross-step and CUDA graph storage.
    assert draft_prefill is not main_prefill and draft_decode is not main_decode
    with pytest.raises(RuntimeError, match="already registered"):
        manager.register_backends(draft)
    manager.finish_backend_registration()
    assert manager.get_backend("main", "decode", 0, microbatch_index=0) is main_decode
    assert manager.get_backend("draft0", "decode", 0, microbatch_index=0) is draft_decode
    with pytest.raises(RuntimeError, match="already finished"):
        manager.register_backends(draft)
    manager.init_shared_workspace()
    # Each step builds its own role's states.
    state = step(prefill=False)
    state.att_state_role = "draft0"
    (state.att_metadata,) = manager.create_att_metadata((state,))
    assert list(state.att_metadata) == [draft_decode.att_config]


@pytest.mark.parametrize(
    "kv_type, group_size, has_q_scale, expected",
    [
        (
            "None",
            None,
            False,
            dict(kv_quant=None, kv_quant_group_size=None, has_q_scale=False),
        ),
        (
            "int8kv",
            8,
            False,
            dict(kv_quant="int8_group", kv_quant_group_size=8, has_q_scale=False),
        ),
        (
            "int4kv",
            32,
            False,
            dict(kv_quant="int4_group", kv_quant_group_size=32, has_q_scale=False),
        ),
        (
            "fp8kv_spt",
            None,
            False,
            dict(kv_quant="fp8_per_tensor", kv_quant_group_size=None, has_q_scale=False),
        ),
        (
            "fp8kv_sph",
            None,
            False,
            dict(kv_quant="fp8_per_head", kv_quant_group_size=None, has_q_scale=False),
        ),
        (
            "fp8kv_sph",
            None,
            True,
            dict(kv_quant="fp8_per_head", kv_quant_group_size=None, has_q_scale=True),
        ),
    ],
)
def test_kv_quant_fields_follow_the_startup_quant(kv_type, group_size, has_q_scale, expected):
    fields = gqa_kv_quant_fields(
        llm_kv_type=kv_type,
        kv_quant_group_size=group_size,
        has_q_scale=has_q_scale,
    )
    assert fields == expected
    from unit_tests.common.attention.build_info import gqa_att

    gqa_att(**{"num_heads": 8, "num_kv_heads": 2, "head_dim": 64, "dtype": torch.bfloat16, **fields})


def test_kv_quant_fields_reject_incomplete_startup_quant():
    with pytest.raises(ValueError, match="kv_quant_group_size"):
        gqa_kv_quant_fields(llm_kv_type="int8kv")
    with pytest.raises(ValueError, match="has_q_scale"):
        gqa_kv_quant_fields(llm_kv_type="int8kv", kv_quant_group_size=8, has_q_scale=True)
    with pytest.raises(ValueError, match="no GQA KV cache layout"):
        gqa_kv_quant_fields(llm_kv_type="fp8kv_dsa")


def test_per_head_q_scale_comes_from_the_calibration_file(tmp_path):
    with_q = tmp_path / "with_q.json"
    with_q.write_text(json.dumps({"q_calibration": {"num_head": 2}}))
    without_q = tmp_path / "without_q.json"
    without_q.write_text(json.dumps({"scales": [1.0]}))
    assert gqa_has_q_scale(llm_kv_type="fp8kv_sph", calibration_config_path=str(with_q))
    assert not gqa_has_q_scale(llm_kv_type="fp8kv_sph", calibration_config_path=str(without_q))
    assert not gqa_has_q_scale(llm_kv_type="fp8kv_spt", calibration_config_path=str(with_q))
    assert not gqa_has_q_scale(llm_kv_type="fp8kv_sph", calibration_config_path=None)


def test_decode_page_table_is_a_view_of_the_reused_buffer():
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend

    manager = AttentionBackendManager()
    manager.finish_backend_registration()
    manager.init_shared_workspace()
    infer_state = step(prefill=False)
    infer_state.attention_backend_manager = manager
    infer_state.microbatch_index = 0
    capacities = dict(page_size=16, max_seq_len=1024, max_decode_rows=8, graph_max_batch_size=4)
    fa3 = init_backend(FA3GQADecodeBackend, gqa(), **capacities)
    with pytest.raises(RuntimeError, match="reused workspace is not initialized"):
        fa3.get_page_table(infer_state)

    manager._reused = torch.empty(1 << 20, dtype=torch.int8)
    manager._workspace_initialized = True
    table = fa3.get_page_table(infer_state)
    assert table.dtype == torch.int32
    assert table.untyped_storage().data_ptr() == manager._reused.data_ptr()
    flashinfer = init_backend(FlashInferGQADecodeBackend, gqa(), **capacities)
    manager._reused_cursor = 0
    indices = flashinfer._fixed_page_indices(infer_state)
    assert indices.dtype == torch.int32
    assert indices.untyped_storage().data_ptr() == manager._reused.data_ptr()


def test_fa3_decode_page_tables_are_cut_from_the_reused_buffer(monkeypatch):
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
    from lightllm.common.basemodel.triton_kernel import fa3_utils

    monkeypatch.setattr(fa3_utils, "page_table_copy", lambda **kwargs: None)
    manager = AttentionBackendManager()
    manager.finish_backend_registration()
    manager._reused = torch.empty(1 << 20, dtype=torch.int8)
    manager._workspace_initialized = True
    infer_state = step(prefill=False)
    infer_state.attention_backend_manager = manager
    capacities = dict(page_size=16, max_seq_len=1024, max_decode_rows=8, graph_max_batch_size=4)
    backend = init_backend(FA3GQADecodeBackend, gqa(), **capacities)

    def decode_step(rows, max_kv_len, microbatch_index, *, reset=True):
        state = step(prefill=False, batch_size=rows)
        state.microbatch_index = microbatch_index
        state.max_kv_seq_len = max_kv_len
        state.attention_backend_manager = manager
        state.b_seq_len.fill_(max_kv_len)
        state.b1_cu_q_seq_len = torch.arange(rows + 1, dtype=torch.int32)
        state.b1_cu_kv_seq_len = torch.arange(rows + 1, dtype=torch.int32) * max_kv_len
        if reset:
            manager._reused_cursor = 0
        return state

    view = backend.create_att_metadata(decode_step(rows=3, max_kv_len=100, microbatch_index=1)).page_table
    assert view.shape == (3, 7) and view.is_contiguous()
    again = backend.create_att_metadata(decode_step(rows=3, max_kv_len=100, microbatch_index=1)).page_table
    assert again.data_ptr() == view.data_ptr()
    other = backend.create_att_metadata(decode_step(rows=2, max_kv_len=32, microbatch_index=0, reset=False)).page_table
    assert other.data_ptr() != view.data_ptr()
    with pytest.raises(AssertionError, match="batch size"):
        backend.create_att_metadata(
            decode_step(
                rows=capacities["max_decode_rows"] + 1,
                max_kv_len=16,
                microbatch_index=0,
            )
        )
    with pytest.raises(AssertionError, match="max KV sequence length"):
        backend.create_att_metadata(decode_step(rows=1, max_kv_len=capacities["max_seq_len"] + 1, microbatch_index=0))


def test_create_att_metadata_isolates_reused_workspace_for_two_microbatches(monkeypatch):
    from lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
    from lightllm.common.basemodel.triton_kernel import fa3_utils

    monkeypatch.setattr(fa3_utils, "page_table_copy", lambda **kwargs: None)
    manager = AttentionBackendManager()
    config = gqa()
    capacities = dict(page_size=16, max_seq_len=1024, max_decode_rows=8, graph_max_batch_size=4)
    backend = init_backend(FA3GQADecodeBackend, config, **capacities)
    manager.group_backends["main"] = {"decode": [{config: backend}, {config: backend}]}
    manager._reused = torch.empty(1 << 20, dtype=torch.int8)
    manager._workspace_initialized = True
    manager.finish_backend_registration()

    def make_state(rows, max_kv_len, index):
        state = step(prefill=False, batch_size=rows)
        state.att_state_role = "main"
        state.microbatch_index = index
        state.max_kv_seq_len = max_kv_len
        state.attention_backend_manager = manager
        state.b_seq_len.fill_(max_kv_len)
        state.b1_cu_q_seq_len = torch.arange(rows + 1, dtype=torch.int32)
        state.b1_cu_kv_seq_len = torch.arange(rows + 1, dtype=torch.int32) * max_kv_len
        return state

    first_meta, second_meta = manager.create_att_metadata((make_state(3, 100, 0), make_state(2, 64, 1)))
    t0, t1 = first_meta[config].page_table, second_meta[config].page_table
    base = manager._reused.data_ptr()
    assert t0.untyped_storage().data_ptr() == base
    assert t1.untyped_storage().data_ptr() == base
    assert t0.data_ptr() + t0.numel() * t0.element_size() <= t1.data_ptr()
    again_meta, _ = manager.create_att_metadata((make_state(3, 100, 0), make_state(2, 64, 1)))
    assert again_meta[config].page_table.data_ptr() == t0.data_ptr()


class FakeState:
    def __init__(self, kv_heads=2, scales=None):
        self.k = torch.empty(16, kv_heads, 64)
        self.scales = scales

    def get_layer_view(self, logical_layer_id):
        return self.k, self.k

    def get_layer_kv_scales(self, logical_layer_id):
        return self.scales


def llama_layer():
    from lightllm.models.llama.layer_infer.transformer_layer_infer import (
        LlamaTransformerLayerInfer,
    )

    return LlamaTransformerLayerInfer(
        3,
        {
            "max_seq_length": 128,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "hidden_size": 512,
        },
    )


def model_with_state(state, **args):
    model = fake_model(**args)
    model.data_type = torch.bfloat16
    model.att_state_role = "draft0"
    model.att_state_manager = SimpleNamespace(
        get_state=lambda **query: state,
        get_full_attention_states=lambda role: (state,),
        get_bounded_attention_states=lambda role: (),
    )
    return model


def test_llama_layer_creates_its_attention_from_startup_quant(cpu_rope, runtime_start_args):
    model = model_with_state(FakeState(), llm_kv_type="int8kv", llm_kv_quant_group_size=8)
    model.layers_infer = [llama_layer()]
    ((prefill, decode),) = layer_backends(register_model(model), "draft0", [3])
    expected = gqa(kv_quant="int8_group", kv_quant_group_size=8)
    assert prefill.att_config == decode.att_config == expected
    assert backend_types(model, "decode")[0].__name__ == "TritonQuantGQADecodeBackend"


def test_only_prefill_attends_inside_image_spans(cpu_rope, runtime_start_args):
    from lightllm.models.neo_chat.layer_infer.transformer_layer_infer import (
        NeoChatTransformerLayerInfer,
    )

    layer = NeoChatTransformerLayerInfer(
        3,
        {
            "max_seq_length": 128,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "hidden_size": 512,
            "head_dim": 64,
        },
    )
    model = model_with_state(FakeState())
    assert layer.attention_config(model) == LayerAttentionConfig(gqa(bidirectional_image_spans=True), gqa())


def test_unsupported_att_configs_fail_when_the_model_loads(cpu_rope, runtime_start_args):
    # FlashInfer cannot run the static FP8 per-head cache that only FA3 supports.
    model = model_with_state(
        FakeState(),
        llm_kv_type="fp8kv_sph",
        att_backend=attention_backends(prefill="flashinfer"),
    )
    model.layers_infer = [llama_layer()]
    with pytest.raises(ValueError, match="does not support"):
        register_model(model)


def test_models_with_attention_states_create_their_layers_attention():
    from lightllm.common.basemodel.basemodel import TpPartBaseModel

    class Layer:
        def __init__(self):
            self.models = []

        def attention_config(self, model):
            self.models.append(model)
            return LayerAttentionConfig(None, gqa())

    model = TpPartBaseModel.__new__(TpPartBaseModel)
    model.__dict__.update(vars(fake_model()))
    model.is_mtp_draft_model = False
    model.layers_infer = [Layer(), Layer()]
    for i, layer in enumerate(model.layers_infer):
        layer.layer_num_ = i
    states = [object()]
    model.att_state_manager = SimpleNamespace(
        get_full_attention_states=lambda role: tuple(states),
        get_bounded_attention_states=lambda role: (),
    )
    manager = model.attention_backend_manager = AttentionBackendManager()

    model._init_att_backend()
    assert all(layer.models == [model] for layer in model.layers_infer)
    (first_prefill, first_decode), (second_prefill, second_decode) = layer_backends(manager, "main", [0, 1])
    assert first_prefill is second_prefill is None
    assert first_decode is second_decode is not None

    # A draft without attention states (FFN-only) registers no backends and builds no attention state.
    states.clear()
    model.is_mtp_draft_model, model.mtp_previous_draft_models = True, []
    model._init_att_backend()
    manager.finish_backend_registration()
    assert manager.has_attention("main") and not manager.has_attention("draft0")


@pytest.mark.parametrize(
    "ssm_state_mode, decode",
    [("native", "TritonGDNDecodeBackend"), ("replay", "ReplayGDNDecodeBackend")],
)
def test_qwen3next_layers_split_into_full_and_linear_attention_groups(
    cpu_rope, runtime_start_args, ssm_state_mode, decode
):
    from lightllm.common.attention.backend.backends.gdn import NativeGDNAttConfig, ReplayGDNAttConfig
    from lightllm.models.qwen3next.layer_infer.transformer_layer_infer import (
        Qwen3NextTransformerLayerInfer,
    )

    net = {
        "max_seq_length": 128,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "hidden_size": 512,
        "full_attention_interval": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
    }
    # Linear attention follows the second value of the backend arguments.
    model = model_with_state(
        FakeState(),
        att_backend={**attention_backends(prefill="triton"), "gdn.prefill": "triton", "kda.prefill": "triton"},
        mtp_step=1,
        ssm_state_mode=ssm_state_mode,
    )
    model.layers_infer = [Qwen3NextTransformerLayerInfer(i, net) for i in range(2)]
    ((linear_prefill, linear_decode),) = layer_backends(register_model(model), "draft0", [0])
    config_cls = ReplayGDNAttConfig if ssm_state_mode == "replay" else NativeGDNAttConfig
    expected = config_cls(
        num_k_heads=2,
        num_v_heads=4,
        k_head_dim=64,
        v_head_dim=64,
        conv_kernel_size=4,
        activation="silu",
        dtype=torch.bfloat16,
        state_draft_capacity=1,
    )
    assert linear_prefill.att_config == linear_decode.att_config == expected
    assert {backend.__name__ for backend in backend_types(model, "decode")} == {
        "TritonGQADecodeBackend",
        decode,
    }
