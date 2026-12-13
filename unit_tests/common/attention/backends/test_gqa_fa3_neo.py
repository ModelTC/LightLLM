"""FA3 GQA prefill over Neo's image spans, with the flash_attn_interface build that supports them."""

import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from lightllm.common.attention.backend.manager import AttentionBackendManager

from lightllm.common.basemodel.infer_struct import InferStateInfo
from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig, GQAAttInputs
from lightllm.common.attention.backend.backends.gqa.gqa_noquant.fa3_prefill import FA3GQAPrefillBackend
from unit_tests.common.attention.backends.step_fixture import (
    configure_infer_state,
    make_infer_state,
)
from lightllm.utils import neo_fa3_utils, sgl_utils
from unit_tests.common.attention.build_info import build_info


def _load_neo(monkeypatch, attention_func):
    interface = None
    if attention_func is not None:
        interface = ModuleType("flash_attn_interface")
        interface.flash_attn_with_kvcache = attention_func
    monkeypatch.setitem(sys.modules, "flash_attn_interface", interface)
    name = "lightllm.utils._neo_fa3_import_test"
    spec = importlib.util.spec_from_file_location(name, neo_fa3_utils.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_recognizes_neo_interface_without_replacing_regular_fa3(monkeypatch):
    def neo_attention(q, image_token_end=None):
        return q

    regular_attention = sgl_utils.flash_attn_with_kvcache
    module = _load_neo(monkeypatch, neo_attention)

    assert module.HAS_NEO_FA3
    assert module.flash_attn_with_kvcache_neo is neo_attention
    assert sgl_utils.flash_attn_with_kvcache is regular_attention


@pytest.mark.parametrize("interface_kind", ["missing", "regular", "legacy_tag"])
def test_unavailable_neo_interface_provides_source_install_instructions(monkeypatch, interface_kind):
    def regular_attention(q):
        return q

    def legacy_attention(q, image_token_tag=None):
        return q

    attention_func = {
        "missing": None,
        "regular": regular_attention,
        "legacy_tag": legacy_attention,
    }[interface_kind]
    with pytest.warns(UserWarning, match="Neo FA3 is unavailable") as warnings:
        module = _load_neo(monkeypatch, attention_func)

    assert not module.HAS_NEO_FA3
    assert module.flash_attn_with_kvcache_neo is None
    message = str(warnings[0].message)
    assert "https://github.com/WANDY666/flash-attention.git" in message
    assert "cd flash-attention/hopper" in message
    assert "FLASH_ATTENTION_FORCE_BUILD=TRUE" in message
    assert "--no-deps --force-reinstall" in message
    assert "--att_backend gqa.prefill=triton" in message


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
@pytest.mark.parametrize("page_size", [1, 16, 64])
def test_prefill_initializes_paged_kv_metadata_and_forwards_image_ends(monkeypatch, page_size):
    def indices(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    image_ends = indices([2 * page_size, 2 * page_size, 0])
    # Each request uses two nonadjacent physical pages, in a different order.
    req_to_token_indexs = indices(
        [
            list(range(2 * page_size, 3 * page_size)) + list(range(page_size)),
            list(range(3 * page_size, 4 * page_size)) + list(range(page_size, 2 * page_size)),
        ]
    )
    infer_state = InferStateInfo()
    infer_state.batch_size = 2
    infer_state.max_kv_seq_len = 2 * page_size
    infer_state.max_q_seq_len = 2
    infer_state.input_ids = torch.zeros(3, dtype=torch.int64, device="cuda")
    infer_state.b_req_idx = indices([1, 0])
    infer_state.b_seq_len = indices([2 * page_size, 2 * page_size - 1])
    infer_state.b1_cu_q_seq_len = indices([0, 2, 3]).long()
    infer_state.b1_cu_kv_seq_len = indices([0, 2 * page_size, 4 * page_size - 1]).long()
    infer_state.b_image_token_end = image_ends
    infer_state.req_manager = SimpleNamespace(req_to_token_indexs=req_to_token_indexs)
    infer_state.is_prefill = True
    # Prefill state does not depend on the image spans, so a text layer's backend builds it.
    text_layer = GQAAttConfig(num_heads=2, num_kv_heads=1, head_dim=16, dtype=torch.bfloat16)
    att_metadata = FA3GQAPrefillBackend(
        role="main",
        att_config=text_layer,
        build_info=build_info(page_size=page_size),
        microbatch_index=0,
    ).create_att_metadata(configure_infer_state(infer_state, attention_backend_manager=AttentionBackendManager()))

    q = torch.randn(3, 2, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(4 * page_size, 1, 16, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    output = torch.randn_like(q)

    def neo_attention(*, image_token_end, **kwargs):
        assert image_token_end is image_ends
        assert kwargs["q"] is q
        assert kwargs["k_cache"].shape == kwargs["v_cache"].shape == (4, page_size, 1, 16)
        torch.testing.assert_close(kwargs["page_table"], indices([[3, 1], [2, 0]]))
        token_indices = req_to_token_indexs[infer_state.b_req_idx]
        torch.testing.assert_close(kwargs["k_cache"][kwargs["page_table"]].flatten(1, 2), k[token_indices])
        torch.testing.assert_close(kwargs["v_cache"][kwargs["page_table"]].flatten(1, 2), v[token_indices])
        torch.testing.assert_close(kwargs["cu_seqlens_q"], indices([0, 2, 3]))
        torch.testing.assert_close(kwargs["cu_seqlens_k_new"], indices([0, 2 * page_size, 4 * page_size - 1]))
        assert kwargs["cache_seqlens"] is infer_state.b_seq_len
        assert kwargs["max_seqlen_q"] == 2
        assert kwargs["causal"] is True
        assert "image_token_tag" not in kwargs
        return output

    monkeypatch.setattr(neo_fa3_utils, "HAS_NEO_FA3", True)
    monkeypatch.setattr(neo_fa3_utils, "flash_attn_with_kvcache_neo", neo_attention)
    att_config = GQAAttConfig(
        num_heads=2,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.bfloat16,
        bidirectional_image_spans=True,
    )
    backend = FA3GQAPrefillBackend(role="main", att_config=att_config, build_info=build_info(), microbatch_index=0)
    actual = backend.forward(
        InferStateInfo(), att_metadata, GQAAttInputs(q=q, k_cache=k, v_cache=v), out=torch.empty_like(q)
    )
    torch.testing.assert_close(actual, output, rtol=0, atol=0)


def test_prefill_missing_extension_reports_install_instructions(monkeypatch):
    monkeypatch.setattr(neo_fa3_utils, "HAS_NEO_FA3", False)
    att_config = GQAAttConfig(
        num_heads=2,
        num_kv_heads=1,
        head_dim=16,
        dtype=torch.bfloat16,
        bidirectional_image_spans=True,
    )
    with pytest.raises(NotImplementedError, match="WANDY666/flash-attention"):
        FA3GQAPrefillBackend(
            role="main",
            att_config=att_config,
            build_info=build_info(),
            microbatch_index=0,
        )
