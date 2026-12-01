"""Construction reads model capacities and shares workspace through the model's manager."""

from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
import torch

from lightllm.common.attention.backends.gqa import GQAAttConfig
from lightllm.common.attention.backends.gqa import fa3 as gqa_fa3
from lightllm.common.attention.backends.gqa.fa3 import FA3GQADecodeBackend, FA3GQAPrefillBackend
from lightllm.common.attention.backends.gqa.flashinfer import FlashInferGQADecodeBackend, FlashInferGQAPrefillBackend
from lightllm.common.attention.backends.mla import MLADecodeAttConfig, MLAPrefillAttConfig
from lightllm.common.attention.backends.mla.fa3 import FA3MLADecodeBackend
from lightllm.common.attention.backends.mla.flashinfer import FlashInferMLADecodeBackend, FlashInferMLAPrefillBackend
from lightllm.common.attention import manager as attention_backend_manager
from lightllm.common.attention.manager import AttentionBackendManager
from unit_tests.common.attention.backends.attention_runner import init_backend
from unit_tests.common.attention.backends.step_fixture import make_infer_state
from lightllm.common.attention.backends.gqa import flashinfer as gqa_flashinfer


def make_step_state(monkeypatch, **overrides):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(gqa_flashinfer, "get_env_start_args", lambda: SimpleNamespace(flashinfer_workspace_size=512))
    fields = dict(page_size=16, model_max_seq_len=64, max_cuda_graph_batch_size=2, max_decode_rows=2)
    return make_infer_state(b_seq_len=torch.tensor([], dtype=torch.int32), **{**fields, **overrides})


def gqa(**fields) -> GQAAttConfig:
    return GQAAttConfig(num_heads=8, num_kv_heads=2, head_dim=64, dtype=torch.bfloat16, **fields)


MLA_COMMON = dict(num_heads=16, qk_rope_head_dim=64, softmax_scale=0.1, dtype=torch.bfloat16)


def test_manager_allocates_one_workspace_of_the_largest_request(monkeypatch):
    allocations = []
    current_device_id = 0

    def fake_empty(size, dtype, device):
        allocations.append((size, dtype, device))
        return torch.zeros(size, dtype=dtype)

    monkeypatch.setattr(attention_backend_manager.torch, "empty", fake_empty)
    infer_state = make_step_state(monkeypatch)
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: current_device_id)

    fp = init_backend(FlashInferGQAPrefillBackend, gqa(), infer_state)
    fp8 = init_backend(FlashInferGQAPrefillBackend, gqa(kv_quant="fp8_per_tensor"), infer_state)
    mla_config = MLAPrefillAttConfig(qk_nope_head_dim=128, v_head_dim=128, **MLA_COMMON)
    mla = init_backend(FlashInferMLAPrefillBackend, mla_config, infer_state)
    assert fp.get_shared_workspace_size() == fp8.get_shared_workspace_size() == 512 * 1024 * 1024
    assert mla.get_shared_workspace_size() == 256 * 1024 * 1024

    manager = AttentionBackendManager()
    manager.group_backends["main"] = {
        "prefill": {fp.att_config: fp, mla.att_config: mla},
        "decode": {fp8.att_config: fp8},
    }
    manager.init_shared_workspace()
    shared = manager.get_shared_workspace()
    assert shared.numel() == 512 * 1024 * 1024 and manager.get_shared_workspace() is shared
    assert [allocation[0] for allocation in allocations] == [512 * 1024 * 1024]
    with pytest.raises(RuntimeError, match="already initialized"):
        manager.init_shared_workspace()


def test_workspace_requests_of_one_name_share_the_largest_storage(monkeypatch):
    monkeypatch.setattr(attention_backend_manager, "get_current_device_id", lambda: 0)
    monkeypatch.setattr(
        attention_backend_manager.torch, "empty", lambda size, dtype, device: torch.zeros(size, dtype=dtype)
    )
    manager = AttentionBackendManager()
    get = manager.get_workspace

    large = get("shared", 2048)
    assert get("shared", 2048) is large
    # A smaller request, as a draft model's, is a prefix view of the existing storage.
    small = get("shared", 1024)
    assert small.data_ptr() == large.data_ptr() and small.numel() == 1024
    assert get("shared", 1024) is small
    # A larger request cannot reuse it, and other names and dtypes never share.
    assert get("shared", 4096).data_ptr() != large.data_ptr()
    assert get("shared", 1024, dtype=torch.float16).data_ptr() != large.data_ptr()
    assert get("other", 1024).data_ptr() != large.data_ptr()
    assert AttentionBackendManager().get_workspace("shared", 2048).data_ptr() != large.data_ptr()
    assert get("shared", 2048) is large
    assert get("shared", 1024) is small


@pytest.mark.parametrize("backend", [FA3GQAPrefillBackend, FA3GQADecodeBackend])
def test_fa3_gqa_pages_like_the_cache_except_fp8_which_uses_single_token_pages(monkeypatch, backend):
    infer_state = make_step_state(monkeypatch)
    assert init_backend(backend, gqa(), infer_state).page_size == 16
    with patch.object(gqa_fa3.logger, "warning") as warning:
        assert init_backend(backend, gqa(kv_quant="fp8_per_head"), infer_state).page_size == 1
    warning.assert_called_once()


def test_flashinfer_pages_like_the_cache_except_fp8_which_uses_single_token_pages(monkeypatch):
    infer_state = make_step_state(monkeypatch)
    assert init_backend(FlashInferGQADecodeBackend, gqa(), infer_state).page_size == 16
    assert init_backend(FlashInferGQADecodeBackend, gqa(kv_quant="fp8_per_tensor"), infer_state).page_size == 1


def test_mla_decode_pages_like_the_cache(monkeypatch):
    infer_state = make_step_state(monkeypatch)
    config = MLADecodeAttConfig(kv_lora_rank=512, **MLA_COMMON)
    assert init_backend(FA3MLADecodeBackend, config, infer_state).page_size == 16
    assert init_backend(FlashInferMLADecodeBackend, config, infer_state).page_size == 16


@pytest.mark.parametrize("backend_cls", [FA3GQADecodeBackend, FlashInferGQADecodeBackend])
def test_construction_does_not_retain_the_step(monkeypatch, backend_cls):
    step = make_step_state(monkeypatch)
    step_ref = weakref.ref(step)
    backend = init_backend(backend_cls, gqa(), step)
    del step
    assert step_ref() is None
    assert backend.page_size == 16


@pytest.mark.parametrize("workspace_mb", [0, -1])
def test_flashinfer_rejects_invalid_workspace_size_before_allocation(monkeypatch, workspace_mb):
    step = make_step_state(monkeypatch)
    monkeypatch.setattr(
        gqa_flashinfer, "get_env_start_args", lambda: SimpleNamespace(flashinfer_workspace_size=workspace_mb)
    )
    backend = init_backend(FlashInferGQAPrefillBackend, gqa(), step)
    manager = AttentionBackendManager()
    manager.group_backends["main"] = {"prefill": {backend.att_config: backend}, "decode": {}}
    with patch.object(attention_backend_manager.torch, "empty") as allocate:
        with pytest.raises(ValueError, match="must be positive"):
            manager.init_shared_workspace()
    allocate.assert_not_called()
