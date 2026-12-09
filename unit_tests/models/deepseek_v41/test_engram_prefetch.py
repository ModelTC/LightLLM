from types import SimpleNamespace

import pytest
import torch

from lightllm.models.deepseek_v41 import engram as engram_module
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel


def test_get_engram_prefill_prefetch_max_rows_defaults_and_validation(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", raising=False)
    assert engram_module.get_engram_prefill_prefetch_max_rows() == 16384

    monkeypatch.setenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", "4096")
    assert engram_module.get_engram_prefill_prefetch_max_rows() == 4096

    monkeypatch.setenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", "0")
    assert engram_module.get_engram_prefill_prefetch_max_rows() == 0

    monkeypatch.setenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", "-1")
    with pytest.raises(ValueError, match="must be >= 0"):
        engram_module.get_engram_prefill_prefetch_max_rows()


@pytest.mark.parametrize("num_tokens,max_rows,expect_prefetch", [(2048, 8192, True), (8192, 8192, True), (8193, 8192, False), (16, 0, False)])
def test_v41_prefill_engram_prefetch_respects_max_rows(monkeypatch, num_tokens, max_rows, expect_prefetch):
    monkeypatch.setenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", str(max_rows))
    prefetched = []

    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.layer_num_ = 1
    layer.decoder_start_layer = 20
    layer.is_kv_source = False
    layer.next_engram = ("layer15_weight", 1)
    layer._hc_attn_in = lambda x, st, lw: (x, x, x, x, x)
    layer.context_attention_forward = lambda x, st, lw: x
    layer._hc_ffn_in = lambda x, res, rm, pm, ap, lw: (x, res, rm, pm, ap)
    layer._ffn = lambda x, st, lw: x
    layer._hc_ffn_out = lambda x, res, rm, pm, fp: (x, fp)

    infer_state = SimpleNamespace(
        skip_decoder=False,
        decoder_is_dummy=False,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream="fake_stream",
        input_ids=torch.zeros((num_tokens,), dtype=torch.int64),
        prefetch_engram=lambda weight, idx: prefetched.append((weight, idx)),
    )
    dummy = torch.zeros((4, 8))
    layer.context_forward(dummy, infer_state, SimpleNamespace())

    if expect_prefetch:
        assert prefetched == [("layer15_weight", 1)]
    else:
        assert prefetched == []


def test_v41_model_context_forward_starts_first_engram_prefetch(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_ENGRAM_PREFILL_PREFETCH_MAX_ROWS", "8192")
    prefetched = []

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.is_mtp_draft_model = False
    model.engram_stream = "stream0"
    model.first_engram = ("layer1_weight", 0)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.model.DeepseekV4TpPartModel._context_forward",
        lambda self, st: "out",
    )

    infer_state = SimpleNamespace(
        engram_stream=None,
        input_ids=torch.zeros((8192,), dtype=torch.int64),
        prefetch_engram=lambda w, i: prefetched.append((w, i)),
    )
    assert model._context_forward(infer_state) == "out"
    assert infer_state.engram_stream == "stream0"
    assert prefetched == [("layer1_weight", 0)]

    prefetched.clear()
    big_state = SimpleNamespace(
        engram_stream=None,
        input_ids=torch.zeros((8193,), dtype=torch.int64),
        prefetch_engram=lambda w, i: prefetched.append((w, i)),
    )
    assert model._context_forward(big_state) == "out"
    assert prefetched == []


def test_hc_attn_in_consumes_prefetched_engram_in_prefill_and_decode(monkeypatch):
    seen = []

    def fake_apply(streams, rows, lw, eps, group, local_embedding=None, text_token_mask=None, sort_rows=False):
        seen.append((local_embedding, sort_rows))
        return streams

    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer.apply_engram_to_streams",
        fake_apply,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer.shifted_hc_pre_norm",
        lambda streams, *a, **kw: (streams, streams, streams, streams),
    )

    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.hc_mult = 2
    layer.embed_dim_ = 4
    layer.engram_layer_index = 0
    layer.eps_ = 1e-6
    layer.hc_eps = 1e-6
    layer.sinkhorn_iters = 1
    layer.has_vision = False

    lw = SimpleNamespace(
        hc_attn_fn_=SimpleNamespace(weight=None),
        hc_attn_scale_=SimpleNamespace(weight=None),
        hc_attn_base_=SimpleNamespace(weight=None),
        attn_norm_=SimpleNamespace(weight=None),
    )
    streams = torch.zeros((3, 8))
    prefetched_state = SimpleNamespace(
        is_prefill=True,
        engram_embedding_row_ids=torch.zeros((3, 1, 2), dtype=torch.int64),
        dist_group=None,
        engram_prefetch=("emb_tensor", "event"),
        take_engram_embedding=lambda: "emb_tensor",
    )
    layer._hc_attn_in(streams, prefetched_state, lw)

    sync_state = SimpleNamespace(
        is_prefill=False,
        engram_embedding_row_ids=torch.zeros((3, 1, 2), dtype=torch.int64),
        dist_group=None,
        engram_prefetch=None,
        take_engram_embedding=lambda: pytest.fail("must not take when engram_prefetch is None"),
    )
    layer._hc_attn_in(streams, sync_state, lw)

    assert seen == [("emb_tensor", True), (None, False)]
