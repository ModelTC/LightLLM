"""RoPE positions during warmup, chunked prefill and decode."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightllm.common.basemodel.batch_objs import ModelInput
from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.models.llama.model import LlamaTpPartModel
from lightllm.models.mistral.model import MistralTpPartModel
from lightllm.models.phi3.model import Phi3TpPartModel
from lightllm.models.qwen.model import QWenTpPartModel

from .helpers import make_model

pytestmark = pytest.mark.usefixtures("cpu_rope")


@pytest.fixture
def prepare_batch(monkeypatch):
    monkeypatch.setattr("lightllm.common.basemodel.basemodel.dist_group_manager.get_group", lambda index: None)
    monkeypatch.setattr("lightllm.models.qwen.model.get_current_device_id", lambda: "cpu")

    def prepare(model, positions, seq_lens, query_lens=None):
        # Supply the outputs of gen_prefill_params or gen_decode_params on CPU.
        def init_positions(state, model):
            state.position_ids = positions
            if query_lens is not None:
                state.b_q_seq_len = torch.tensor(query_lens, dtype=torch.int32)

        monkeypatch.setattr(InferStateInfo, "init_some_extra_state", init_positions)
        model.hidden_collector_prototype = SimpleNamespace(new_instance=lambda: None)
        model.req_manager = model.att_state_manager = model.attention_backend_manager = None
        model.return_all_prompt_logics = False
        model._select_mem_indexes = lambda batch: None

        batch = Mock(
            spec=ModelInput,
            is_prefill=query_lens is not None,
            batch_size=len(seq_lens),
            total_token_num=sum(seq_lens),
            max_q_seq_len=max(query_lens) if query_lens is not None else 1,
            b_req_idx=torch.arange(len(seq_lens), dtype=torch.int32),
            b_seq_len=torch.tensor(seq_lens, dtype=torch.int32),
            max_kv_seq_len=max(seq_lens),
        )
        return model._create_inferstate(batch)

    return prepare


def test_tables_cover_prefill_warmup():
    llama = make_model(
        LlamaTpPartModel,
        {"rope_theta": 10000.0, "max_position_embeddings": 4096},
        num_layers=1,
        max_seq_length=4112,
        batch_max_tokens=16384,
    )
    assert llama.layers_infer[0].rope.config.max_position == 16384
    assert llama.layers_infer[0].rope.cos_cached.shape[0] == 16384


def _make_qwen_model(use_dynamic_ntk, use_logn_attn):
    config = {
        "rotary_emb_base": 10000.0,
        "max_position_embeddings": 8192,
        "seq_length": 2048,
        "use_dynamic_ntk": use_dynamic_ntk,
        "use_logn_attn": use_logn_attn,
    }
    model = make_model(QWenTpPartModel, config, num_layers=1, max_seq_length=4112, batch_max_tokens=16384)
    model._init_custom()
    return model


def test_qwen_dynamic_ntk_uses_the_actual_table_stride(prepare_batch):
    qwen = _make_qwen_model(use_dynamic_ntk=True, use_logn_attn=True)
    rope = qwen.layers_infer[0].rope
    assert rope.config.max_position == 16384
    assert rope.cos_cached.shape[0] == 3 * 16384

    positions = torch.arange(16384, dtype=torch.int32)
    state = prepare_batch(qwen, positions, seq_lens=[16384], query_lens=[16384])
    assert torch.equal(state.logn_values, qwen.logn_tensor)
    assert torch.equal(state.position_ids, torch.arange(2 * 16384, 3 * 16384))

    lengths = [1, 1025, 2048, 2049, 4096, 4097, 8192, 16384]
    positions = torch.tensor(lengths, dtype=torch.int32) - 1
    decode = prepare_batch(qwen, positions, seq_lens=lengths)
    expected_logn = torch.tensor([max(1.0, math.log(length, 2048)) for length in lengths])
    torch.testing.assert_close(decode.logn_values, expected_logn)
    expected_blocks = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
    assert torch.equal(decode.position_ids, expected_blocks * 16384 + positions)


def test_qwen_ntk_without_logn_uses_cumulative_lengths(prepare_batch):
    model = _make_qwen_model(use_dynamic_ntk=True, use_logn_attn=False)
    positions = torch.tensor([2047, 2047, 2048], dtype=torch.int32)
    state = prepare_batch(model, positions, seq_lens=[2048, 2049], query_lens=[1, 2])
    assert state.logn_values is None
    assert state.position_ids.tolist() == [2047, 16384 + 2047, 16384 + 2048]


def test_qwen_logn_without_ntk_keeps_original_positions(prepare_batch):
    model = _make_qwen_model(use_dynamic_ntk=False, use_logn_attn=True)
    positions = torch.tensor([4095], dtype=torch.int32)
    state = prepare_batch(model, positions, seq_lens=[4096])
    assert state.position_ids is positions
    assert state.logn_values.item() == pytest.approx(math.log(4096, 2048))


def test_ntk_alpha_set_works_without_qwen_flags(prepare_batch, monkeypatch):
    config = {
        "rope_theta": 10000.0,
        "rope_scaling": {"rope_type": "ntk_alpha_set", "seq_length": 32, "max_position_embeddings": 128},
    }
    model = make_model(QWenTpPartModel, config, num_layers=2, max_seq_length=128)
    monkeypatch.setattr(LlamaTpPartModel, "_init_config", lambda self: None)
    model._init_config()
    model._init_custom()
    positions = torch.tensor([31, 32, 64], dtype=torch.int32)
    state = prepare_batch(model, positions, seq_lens=[32, 33, 65])
    assert state.position_ids.tolist() == [31, 128 + 32, 256 + 64]


@pytest.mark.parametrize("model_class", [LlamaTpPartModel, MistralTpPartModel, Phi3TpPartModel, QWenTpPartModel])
def test_single_table_keeps_original_positions(prepare_batch, model_class):
    model = make_model(model_class, {"rope_theta": 10000.0}, num_layers=1)
    model._init_custom()
    positions = torch.tensor([31, 95], dtype=torch.int32)
    state = prepare_batch(model, positions, seq_lens=[32, 96])
    assert state.position_ids is positions


def _make_longrope_model(rope_type):
    config = {
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "original_max_position_embeddings": 64,
        "rope_scaling": {
            "type": rope_type,
            "short_factor": [1.0] * 32,
            "long_factor": [2.0] * 32,
        },
    }
    model = make_model(Phi3TpPartModel, config, num_layers=1, head_dim=64, max_seq_length=128)
    model._init_custom()
    return model


def test_longrope_selects_short_and_long_blocks_per_request(prepare_batch):
    model = _make_longrope_model(rope_type="longrope")
    original = 64
    rope = model.layers_infer[0].rope
    assert rope.cos_cached.shape == (original + 128, 32)

    positions = torch.cat([torch.arange(32, dtype=torch.int32), torch.arange(96, dtype=torch.int32)])
    prefill = prepare_batch(model, positions, seq_lens=[32, 96], query_lens=[32, 96])
    assert torch.equal(prefill.position_ids[:32], torch.arange(32, dtype=torch.int32))
    assert torch.equal(prefill.position_ids[32:], torch.arange(96, dtype=torch.int32) + original)

    positions = torch.tensor([31, 95], dtype=torch.int32)
    decode = prepare_batch(model, positions, seq_lens=[32, 96])
    assert decode.position_ids.tolist() == [31, 95 + original]


def test_longrope_chunked_prefill_uses_cumulative_seq_len(prepare_batch):
    model = _make_longrope_model(rope_type="su")
    positions = torch.tensor([63, 63, 64], dtype=torch.int32)
    state = prepare_batch(model, positions, seq_lens=[64, 65], query_lens=[1, 2])
    assert state.position_ids.tolist() == [63, 63 + 64, 64 + 64]
