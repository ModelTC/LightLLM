"""Construction reads model capacities and shares workspace through the model's manager."""

from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
import torch

from lightllm.common.attention_backend.backends.gqa.gqa_noquant.fa3_decode import FA3GQADecodeBackend
from lightllm.common.attention_backend.backends.gqa.gqa_noquant.fa3_prefill import FA3GQAPrefillBackend
from lightllm.common.attention_backend.backends.gqa.gqa_noquant import flashinfer_decode as gqa_flashinfer_decode
from lightllm.common.attention_backend.backends.gqa.gqa_noquant import flashinfer_prefill as gqa_flashinfer_prefill
from lightllm.common.attention_backend.backends.gqa.gqa_noquant.flashinfer_decode import FlashInferGQADecodeBackend
from lightllm.common.attention_backend.backends.gqa.gqa_noquant.flashinfer_prefill import FlashInferGQAPrefillBackend
from lightllm.common.attention_backend.backends.gqa.gqa_fp8kv.fa3_decode import FP8FA3GQADecodeBackend
from lightllm.common.attention_backend.backends.gqa.gqa_fp8kv.fa3_prefill import FP8FA3GQAPrefillBackend
from lightllm.common.attention_backend.backends.gqa.gqa_fp8kv.flashinfer_decode import FP8FlashInferGQADecodeBackend
from lightllm.common.attention_backend.backends.gqa.gqa_fp8kv.flashinfer_prefill import FP8FlashInferGQAPrefillBackend
from lightllm.common.attention_backend.backends.mla import (
    MLADecodeAttConfig,
    MLAPrefillAttConfig,
)
from lightllm.common.attention_backend.backends.mla.fa3_decode import FA3MLADecodeBackend
from lightllm.common.attention_backend.backends.mla.flashinfer_decode import FlashInferMLADecodeBackend
from lightllm.common.attention_backend.backends.mla.flashinfer_prefill import FlashInferMLAPrefillBackend
from lightllm.common.attention_backend import manager as attention_backend_manager
from lightllm.common.attention_backend.manager import AttentionBackendManager
from unit_tests.common.attention.backends.attention_runner import init_backend
from unit_tests.common.attention.backends.step_fixture import make_infer_state


STEP_CAPACITIES = dict(page_size=16, max_seq_len=64, graph_max_batch_size=2, max_decode_rows=2)


def make_step_state(monkeypatch, **overrides):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    for module in (gqa_flashinfer_prefill, gqa_flashinfer_decode):
        monkeypatch.setattr(
            module,
            "get_env_start_args",
            lambda: SimpleNamespace(flashinfer_workspace_size=512),
        )
    return make_infer_state(b_seq_len=torch.tensor([], dtype=torch.int32), **overrides)


def gqa(**fields):
    from unit_tests.common.attention.build_info import gqa_att

    return gqa_att(num_heads=8, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16, **fields)


MLA_COMMON = dict(num_heads=16, qk_rope_head_dim=64, softmax_scale=0.1, dtype=torch.bfloat16)


def test_manager_allocates_one_workspace_of_the_largest_request(monkeypatch):
    allocations = []
    current_device_id = 0

    def fake_empty(size, dtype, device):
        allocations.append((size, dtype, device))
        return torch.zeros(size, dtype=dtype)

    monkeypatch.setattr(attention_backend_manager.torch, "empty", fake_empty)
    make_step_state(monkeypatch)
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: current_device_id)

    fp = init_backend(FlashInferGQAPrefillBackend, gqa(), **STEP_CAPACITIES)
    fp8 = init_backend(FP8FlashInferGQAPrefillBackend, gqa(kv_quant="fp8_per_tensor"), **STEP_CAPACITIES)
    mla_config = MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **MLA_COMMON)
    mla = init_backend(FlashInferMLAPrefillBackend, mla_config, **STEP_CAPACITIES)
    assert fp.get_scratch_buffer_bytes() == fp8.get_scratch_buffer_bytes() == 512 * 1024 * 1024
    assert mla.get_scratch_buffer_bytes() == 256 * 1024 * 1024

    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {0: {fp.att_config: fp, mla.att_config: mla}},
        "decode": {0: {fp8.att_config: fp8}},
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()
    scratch = manager.scratch_tensor()
    assert scratch.numel() == 512 * 1024 * 1024 + 256 * 1024
    assert scratch is manager.scratch_tensor()
    assert manager._reused is None
    assert [allocation[0] for allocation in allocations] == [512 * 1024 * 1024 + 256 * 1024]
    with pytest.raises(RuntimeError, match="already initialized"):
        manager.init_shared_workspace()


def test_shared_regions_keep_the_largest_claim_and_stay_disjoint(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {
            0: {
                1: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 0,
                    get_reused_buffer_bytes=lambda: 2048,
                )
            }
        },
        "decode": {},
    }
    with pytest.raises(RuntimeError, match="not finished"):
        manager.alloc_reused_bytes(nbytes=16)
    manager.finish_backend_registration()
    manager.init_shared_workspace()
    large = manager.alloc_reused_bytes(nbytes=2048)
    # The next role phase resets, then cuts forward from the start again.
    manager._reset_reused_bytes()
    small = manager.alloc_reused_bytes(nbytes=1024)
    other = manager.alloc_reused_bytes(nbytes=1024)
    with pytest.raises(RuntimeError, match="reused allocation"):
        manager.alloc_reused_bytes(nbytes=16)
    assert manager._reused_cursor == 2048
    manager._reset_reused_bytes()
    again = manager.alloc_reused_bytes(nbytes=1024)
    assert again.data_ptr() == small.data_ptr()
    assert manager._reused_cursor == 1024

    assert large.numel() == 2048 and small.numel() == 1024
    assert small.data_ptr() == large.data_ptr()
    assert other.data_ptr() != large.data_ptr() and other.numel() == 1024
    other_manager = AttentionBackendManager()
    other_manager.group_backends["main"] = {
        "prefill": {
            0: {
                1: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 0,
                    get_reused_buffer_bytes=lambda: 2048,
                )
            }
        },
        "decode": {},
    }
    other_manager.finish_backend_registration()
    other_manager.init_shared_workspace()
    other_span = other_manager.alloc_reused_bytes(nbytes=2048)
    assert other_span.data_ptr() != large.data_ptr()
    assert other_span.numel() == 2048


def test_scratch_takes_the_max_and_readonly_regions_are_added(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    backend = SimpleNamespace(
        get_scratch_buffer_bytes=lambda: 8000,
        get_reused_buffer_bytes=lambda: 512,
    )
    manager = AttentionBackendManager()
    manager.group_backends["main"] = {"prefill": {0: {1: backend}}, "decode": {}}
    manager.finish_backend_registration()
    manager.init_shared_workspace()
    cu = manager.alloc_reused_bytes(nbytes=64)
    page = manager.alloc_reused_bytes(nbytes=128)

    scratch = manager.scratch_tensor()
    assert scratch.numel() == 8000 + 256 * 1024
    assert cu.numel() == 64 and page.numel() == 128
    assert cu.data_ptr() != scratch.data_ptr()
    assert page.data_ptr() - cu.data_ptr() == 256
    assert manager._reused.numel() == 512
    assert manager._scratch is scratch


def test_scratch_alloc_reuses_the_prefix_after_reset(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    manager = AttentionBackendManager()
    # 100 + 200 stays live until reset, so the reported high water is 300.
    manager.group_backends["main"] = {
        "prefill": {
            0: {
                1: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 300,
                    get_reused_buffer_bytes=lambda: 0,
                )
            }
        },
        "decode": {},
    }
    manager.finish_backend_registration()
    with pytest.raises(RuntimeError, match="scratch workspace is not initialized"):
        manager.alloc_scratch_bytes(nbytes=16)
    manager.init_shared_workspace()

    assert manager.scratch_tensor().numel() == 300 + 256 * 1024
    first = manager.alloc_scratch_bytes(nbytes=100)
    second = manager.alloc_scratch_bytes(nbytes=200)
    assert first.numel() == 100 and second.numel() == 200
    # 100 rounds up to 256, then 200 rounds up to another 256.
    assert second.data_ptr() - first.data_ptr() == 256
    assert manager._scratch_cursor == 512
    with pytest.raises(RuntimeError, match="scratch allocation"):
        manager.alloc_scratch_bytes(nbytes=manager.scratch_tensor().numel())

    manager.reset_scratch()
    again = manager.alloc_scratch_bytes(nbytes=100)
    assert again.data_ptr() == first.data_ptr()
    assert manager._scratch_cursor == 256


def test_backend_readonly_takes_the_max_across_role_phases(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {
            0: {
                1: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 0,
                    get_reused_buffer_bytes=lambda: 1536,
                )
            }
        },
        "decode": {},
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()
    prefill_a = manager.alloc_reused_bytes(nbytes=600)
    prefill_b = manager.alloc_reused_bytes(nbytes=600)
    manager._reset_reused_bytes()
    decode = manager.alloc_reused_bytes(nbytes=1000)
    manager._reset_reused_bytes()
    draft = manager.alloc_reused_bytes(nbytes=400)

    assert prefill_a.data_ptr() == decode.data_ptr() == draft.data_ptr()
    assert prefill_b.data_ptr() - prefill_a.data_ptr() == 768
    assert manager._reused.numel() == 1536
    assert manager._scratch is None


def test_a_prefill_node_does_not_reserve_decode_reused_bytes(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    monkeypatch.setattr(
        attention_backend_manager,
        "get_env_start_args",
        lambda: SimpleNamespace(run_mode="prefill"),
    )

    def backend(nbytes: int) -> SimpleNamespace:
        return SimpleNamespace(
            get_scratch_buffer_bytes=lambda: 0,
            get_reused_buffer_bytes=lambda: nbytes,
        )

    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {0: {1: backend(nbytes=256)}},
        "decode": {0: {2: backend(nbytes=4096)}},
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()

    assert manager._reused.numel() == 256


def test_each_microbatch_instance_adds_its_own_reused_cut(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    monkeypatch.setattr(
        attention_backend_manager,
        "get_env_start_args",
        lambda: SimpleNamespace(run_mode="normal"),
    )

    def backend(nbytes: int) -> SimpleNamespace:
        return SimpleNamespace(
            get_scratch_buffer_bytes=lambda: 0,
            get_reused_buffer_bytes=lambda: nbytes,
        )

    manager = AttentionBackendManager()
    # 100 aligns to 256. Two microbatch instances of the main role sum to 512.
    # A role that only registered index 0 sums to 256, so the shared buffer stays 512.
    manager.group_backends["main"] = {
        "prefill": {},
        "decode": {0: {1: backend(nbytes=100)}, 1: {1: backend(nbytes=100)}},
    }
    manager.group_backends["draft0"] = {
        "prefill": {},
        "decode": {0: {1: backend(nbytes=100)}},
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()

    assert manager._reused.numel() == 512


def test_reused_bytes_take_the_max_of_each_role_phase(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )

    def backend(nbytes: int) -> SimpleNamespace:
        return SimpleNamespace(
            get_scratch_buffer_bytes=lambda: 0,
            get_reused_buffer_bytes=lambda: nbytes,
        )

    manager = AttentionBackendManager()
    # Two prefill cuts add. Decode and the draft are separate groups and do not add.
    manager.group_backends["main"] = {
        "prefill": {0: {1: backend(nbytes=600), 2: backend(nbytes=600)}},
        "decode": {0: {3: backend(nbytes=1000)}},
    }
    manager.group_backends["draft0"] = {
        "prefill": {},
        "decode": {0: {4: backend(nbytes=400)}},
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()

    # Prefill 600 + 600 aligns to 1536. Decode 1000 aligns to 1024. Draft 400 aligns to 512.
    assert manager._reused.numel() == 1536
    assert manager._scratch is None


def test_a_role_overlaps_its_prefill_and_decode_cuts(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {
            0: {
                1: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 0,
                    get_reused_buffer_bytes=lambda: 600,
                ),
                2: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 0,
                    get_reused_buffer_bytes=lambda: 600,
                ),
            }
        },
        "decode": {
            0: {
                3: SimpleNamespace(
                    get_scratch_buffer_bytes=lambda: 0,
                    get_reused_buffer_bytes=lambda: 1000,
                )
            }
        },
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()
    prefill_a = manager.alloc_reused_bytes(nbytes=600)
    prefill_b = manager.alloc_reused_bytes(nbytes=600)
    manager._reset_reused_bytes()
    decode = manager.alloc_reused_bytes(nbytes=1000)

    assert prefill_a.data_ptr() == decode.data_ptr()
    assert prefill_b.data_ptr() - prefill_a.data_ptr() == 768
    assert manager._reused.numel() == 1536


def test_overlap_metadata_cuts_the_second_microbatch_after_the_first(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch,
        "empty",
        lambda size, dtype, device: torch.zeros(size, dtype=dtype),
    )
    manager = AttentionBackendManager()
    cuts = []

    def create_att_metadata(infer_state):
        cuts.append(manager.alloc_reused_bytes(nbytes=128))
        return infer_state.microbatch_index

    one = SimpleNamespace(
        get_scratch_buffer_bytes=lambda: 0,
        get_reused_buffer_bytes=lambda: 256,
        create_att_metadata=create_att_metadata,
    )
    manager.group_backends["main"] = {
        "prefill": {0: {1: one}, 1: {1: one}},
        "decode": {},
    }
    manager.finish_backend_registration()
    manager.init_shared_workspace()

    def state(index: int) -> SimpleNamespace:
        return SimpleNamespace(att_state_role="main", is_prefill=True, microbatch_index=index)

    first, second = manager.create_microbatch_overlap_att_metadata(
        infer_state=state(index=0),
        infer_state1=state(index=1),
    )
    assert first[1] == 0 and second[1] == 1
    assert cuts[1].data_ptr() - cuts[0].data_ptr() == 256
    with pytest.raises(AssertionError, match="indexes 0 and 1"):
        manager.create_microbatch_overlap_att_metadata(
            infer_state=state(index=1),
            infer_state1=state(index=0),
        )


@pytest.mark.parametrize("backend", [FA3GQAPrefillBackend, FA3GQADecodeBackend])
def test_fa3_gqa_pages_like_the_cache(monkeypatch, backend):
    make_step_state(monkeypatch)
    built = init_backend(backend, gqa(), **STEP_CAPACITIES)
    assert built.page_size == 16
    assert built.infer_page_size == 16


@pytest.mark.parametrize("backend", [FP8FA3GQAPrefillBackend, FP8FA3GQADecodeBackend])
def test_fp8_fa3_uses_single_token_pages(monkeypatch, backend):
    make_step_state(monkeypatch)
    built = init_backend(backend, gqa(kv_quant="fp8_per_head"), **STEP_CAPACITIES)
    assert built.page_size == 16
    assert built.infer_page_size == 1


def test_flashinfer_pages_like_the_cache_and_fp8_uses_single_token_pages(monkeypatch):
    make_step_state(monkeypatch)
    plain = init_backend(FlashInferGQADecodeBackend, gqa(), **STEP_CAPACITIES)
    assert plain.page_size == 16
    assert plain.infer_page_size == 16
    fp8 = init_backend(FP8FlashInferGQADecodeBackend, gqa(kv_quant="fp8_per_tensor"), **STEP_CAPACITIES)
    assert fp8.page_size == 16
    assert fp8.infer_page_size == 1


def test_mla_decode_pages_like_the_cache(monkeypatch):
    make_step_state(monkeypatch)
    config = MLADecodeAttConfig(kv_lora_rank=512, **MLA_COMMON)
    for backend in (FA3MLADecodeBackend, FlashInferMLADecodeBackend):
        built = init_backend(backend, config, **STEP_CAPACITIES)
        assert built.page_size == 16
        assert built.infer_page_size == 16


def test_infer_page_size_follows_the_env_and_must_divide_page_size(monkeypatch):
    make_step_state(monkeypatch)
    monkeypatch.setenv("LIGHTLLM_INFER_PAGE_SIZE", "4")
    built = init_backend(FA3GQADecodeBackend, gqa(), **STEP_CAPACITIES)
    assert built.page_size == 16
    assert built.infer_page_size == 4
    fp8 = init_backend(FP8FA3GQADecodeBackend, gqa(kv_quant="fp8_per_head"), **STEP_CAPACITIES)
    assert fp8.infer_page_size == 1
    monkeypatch.setenv("LIGHTLLM_INFER_PAGE_SIZE", "3")
    with pytest.raises(AssertionError, match="infer_page_size"):
        init_backend(FA3GQADecodeBackend, gqa(), **STEP_CAPACITIES)


@pytest.mark.parametrize("backend_cls", [FA3GQADecodeBackend, FlashInferGQADecodeBackend])
def test_construction_does_not_retain_the_step(monkeypatch, backend_cls):
    step = make_step_state(monkeypatch)
    step_ref = weakref.ref(step)
    backend = init_backend(backend_cls, gqa(), **STEP_CAPACITIES)
    del step
    assert step_ref() is None
    assert backend.page_size == 16


@pytest.mark.parametrize("workspace_mb", [0, -1])
def test_flashinfer_rejects_invalid_workspace_size_before_allocation(monkeypatch, workspace_mb):
    make_step_state(monkeypatch)
    monkeypatch.setattr(
        gqa_flashinfer_prefill,
        "get_env_start_args",
        lambda: SimpleNamespace(flashinfer_workspace_size=workspace_mb),
    )
    backend = init_backend(FlashInferGQAPrefillBackend, gqa(), **STEP_CAPACITIES)
    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {0: {backend.att_config: backend}},
        "decode": {},
    }
    manager.finish_backend_registration()
    with patch.object(attention_backend_manager.torch, "empty") as allocate:
        with pytest.raises(ValueError, match="must be positive"):
            manager.init_shared_workspace()
    allocate.assert_not_called()
