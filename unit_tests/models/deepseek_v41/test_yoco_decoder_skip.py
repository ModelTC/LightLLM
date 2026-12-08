from types import SimpleNamespace

import pytest
import torch

from lightllm.common.attention_state.bounded_att.sliding_window.fp8_e8m0_swa_state import (
    FP8E8M0SlidingWindowConfig,
    FP8E8M0SlidingWindowState,
)
from lightllm.models.deepseek_v41.layer_infer.post_layer_infer import DeepseekV41PostLayerInfer
from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import (
    DeepseekV41TransformerLayerInfer,
)
from lightllm.models.deepseek_v41.model import (
    DeepseekV41LayerHiddenCollector,
    DeepseekV41TpPartModel,
)
from lightllm.utils.envs_utils import (
    is_yoco_encoder_only_swa_checkpoint_enabled,
    is_yoco_skip_intermediate_decoder_enabled,
)


def test_yoco_env_flags_default_off_and_toggle(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", raising=False)
    monkeypatch.delenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", raising=False)
    assert not is_yoco_skip_intermediate_decoder_enabled()
    assert not is_yoco_encoder_only_swa_checkpoint_enabled()

    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1")
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", "true")
    assert is_yoco_skip_intermediate_decoder_enabled()
    assert is_yoco_encoder_only_swa_checkpoint_enabled()


@pytest.mark.parametrize(
    "enabled,has_output,peer_has_decoder,all_prompt_logics,expect_skip,expect_dummy",
    [
        (False, [False, False], False, False, False, False),
        (True, [False, False], False, False, True, False),
        (True, [False, True], True, False, False, False),
        (True, [False, False], True, False, False, True),
        (True, [False, False], False, True, False, False),
    ],
)
def test_create_inferstate_sets_yoco_skip_and_dummy_flags(
    monkeypatch, enabled, has_output, peer_has_decoder, all_prompt_logics, expect_skip, expect_dummy
):
    monkeypatch.setenv("LIGHTLLM_YOCO_SKIP_INTERMEDIATE_DECODER", "1" if enabled else "0")

    base_state = SimpleNamespace(
        is_prefill=True,
        b_prefill_has_output_cpu=None,
        skip_decoder=False,
        decoder_is_dummy=False,
    )
    monkeypatch.setattr(
        "lightllm.models.deepseek_v4.model.DeepseekV4TpPartModel._create_inferstate",
        lambda self, model_input, microbatch_index=0: base_state,
    )

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.is_mtp_draft_model = False
    model.return_all_prompt_logics = all_prompt_logics
    model._sync_prefill_has_decoder = lambda local: bool(local or peer_has_decoder)

    model_input = SimpleNamespace(b_prefill_has_output_cpu=has_output)
    state = model._create_inferstate(model_input)
    assert state.skip_decoder is expect_skip
    assert state.decoder_is_dummy is expect_dummy


def test_sync_prefill_has_decoder_uses_gloo_max_all_reduce(monkeypatch):
    calls = []
    fake_group = object()

    def fake_all_reduce(tensor, op, group):
        calls.append((int(tensor[0].item()), op, group))
        tensor[0] = 1

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        "lightllm.models.deepseek_v41.model.dist_group_manager",
        SimpleNamespace(dp_control_group=fake_group),
    )

    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.args = SimpleNamespace(dp=8, enable_ep_moe=True)
    model._decoder_sync_tensor = torch.zeros(1, dtype=torch.int32, device="cpu")

    assert model._sync_prefill_has_decoder(False) is True
    assert calls == [(0, torch.distributed.ReduceOp.MAX, fake_group)]


def test_yoco_skip_decoder_writes_global_kv_on_boundary_and_skips_decoder_layers():
    events = []

    def make_layer(layer_num, is_kv_source):
        layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
        layer.layer_num_ = layer_num
        layer.decoder_start_layer = 20
        layer.is_kv_source = is_kv_source
        layer.next_engram = None
        layer.hc_mult = 2
        layer.embed_dim_ = 4
        layer._hc_attn_in = lambda x, st, lw: (
            events.append((layer_num, "hc_attn_in")) or (x[0] if isinstance(x, tuple) else x),
            x,
            x,
            x,
            x,
        )
        layer._write_global_kv = lambda x, st, lw: events.append((layer_num, "write_global_kv", x.shape[0]))
        layer.context_attention_forward = lambda x, st, lw: events.append((layer_num, "attn", x.shape[0])) or x
        layer._hc_ffn_in = lambda x, res, rm, pm, ap, lw: (x, res, rm, pm, ap)
        layer._ffn = lambda x, st, lw: events.append((layer_num, "ffn", x.shape[0])) or x
        layer._hc_ffn_out = lambda x, res, rm, pm, fp: (x, fp)
        return layer

    state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=True,
        decoder_is_dummy=False,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream=None,
        input_ids=torch.zeros((6,), dtype=torch.int64),
    )
    x = torch.ones((6, 8))
    lw = SimpleNamespace()

    # Layer 19 (encoder kv_source): runs full encoder + global KV.
    out19 = make_layer(19, is_kv_source=True).context_forward(x, state, lw)
    # Layer 20 (boundary kv_source = decoder_start_layer): writes global KV, then skips attn + ffn.
    out20 = make_layer(20, is_kv_source=True).context_forward(out19, state, lw)
    # Layer 21 (decoder): completely skipped.
    out21 = make_layer(21, is_kv_source=False).context_forward(out20, state, lw)

    assert out20[0].shape == (0, 8)
    assert out21 is out20
    assert events == [
        (19, "hc_attn_in"),
        (19, "write_global_kv", 6),
        (19, "attn", 6),
        (19, "ffn", 6),
        (20, "hc_attn_in"),
        (20, "write_global_kv", 6),
    ]


def test_yoco_dummy_decoder_slices_to_one_hold_row_after_global_kv():
    events = []
    dummy_state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=False,
        decoder_is_dummy=False,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream=None,
        input_ids=torch.ones((1,), dtype=torch.int64),
    )

    state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=False,
        decoder_is_dummy=True,
        decoder_state=None,
        return_all_prompt_logics=False,
        engram_stream=None,
        input_ids=torch.zeros((6,), dtype=torch.int64),
        init_dummy_decoder_state=lambda: setattr(state, "decoder_state", dummy_state) or dummy_state,
    )

    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.layer_num_ = 20
    layer.decoder_start_layer = 20
    layer.is_kv_source = True
    layer.next_engram = None
    layer.hc_mult = 2
    layer.embed_dim_ = 4
    layer._hc_attn_in = lambda x, st, lw: (x, x, x, x, x)
    layer._write_global_kv = lambda x, st, lw: events.append(("write_global_kv", x.shape[0]))
    layer.context_attention_forward = lambda x, st, lw: events.append(("attn", x.shape[0])) or x
    layer._hc_ffn_in = lambda x, res, rm, pm, ap, lw: (x, res, rm, pm, ap)
    layer._ffn = lambda x, st, lw: events.append(("ffn", x.shape[0])) or x
    layer._hc_ffn_out = lambda x, res, rm, pm, fp: (x, fp)

    out, _ = layer.context_forward(torch.ones((6, 8)), state, SimpleNamespace())
    assert out.shape == (1, 8)
    assert events == [("write_global_kv", 6), ("attn", 1), ("ffn", 1)]


def test_post_layer_and_hidden_collector_skip_work_on_skipped_decoder():
    post = DeepseekV41PostLayerInfer.__new__(DeepseekV41PostLayerInfer)
    state = SimpleNamespace(
        is_prefill=True,
        skip_decoder=True,
        decoder_is_dummy=False,
        batch_size=3,
        b_req_idx=torch.zeros((3,), dtype=torch.int32),
    )
    lw = SimpleNamespace(lm_head_weight_=SimpleNamespace(vocab_size=32))
    out = post.token_forward((torch.empty((0, 8)), torch.empty((0, 2))), state, lw)
    assert out.logits.shape == (3, 32)
    assert torch.all(out.logits == 0)

    collector = DeepseekV41LayerHiddenCollector.__new__(DeepseekV41LayerHiddenCollector)
    collector.layer_ids = frozenset({10, 20})
    collector.model = SimpleNamespace(config={"hidden_size": 16}, data_type=torch.bfloat16)
    collector.layer_hiddens = [torch.ones((6, 16), dtype=torch.bfloat16)]
    mtp_out = collector.finalize(state)
    assert mtp_out.spec_hidden.shape == (0, 32)
    assert collector.layer_hiddens == []


def test_encoder_only_swa_checkpoint_shrinks_page_pools_but_preserves_runtime_and_pd(monkeypatch):
    monkeypatch.setenv("LIGHTLLM_YOCO_ENCODER_ONLY_SWA_CHECKPOINT", "1")
    monkeypatch.setattr(
        "lightllm.common.attention_state.bounded_att.utils.get_env_start_args",
        lambda: SimpleNamespace(enable_dp_prompt_cache_fetch=False),
    )
    model_config = {
        "kv_source_layer_ids": [19, 20],
        "compress_ratios": [0] * 19 + [2, 1] + [0] * 19,
        "sliding_window": 128,
        "head_dim": 576,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
    }
    args = SimpleNamespace(mtp_step=0, enable_prompt_logprobs=False)
    states = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=model_config,
        args=args,
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=4,
        device="cpu",
    )
    swa_state = next(s for s in states if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_state.config.checkpoint_layer_count == 20
    assert swa_state.swa_buffer.shape[0] == 40

    swa_state.initialize_page_pools(big_page_capacity=2, small_page_capacity=2, device="cpu", pin_memory=False)
    assert swa_state.big_pages_pool.buffer.shape[1] == 20
    assert swa_state.small_pages_pool.buffer.shape[1] == 20
    assert swa_state.get_cpu_transfer_regions()[0].shape[0] == 20
    # PD transfer always carries the full 40 runtime layers for decode.
    assert swa_state.get_pd_transfer_regions()[0].shape[0] == 40

    # Prompt logprobs disables encoder-only SWA checkpoints.
    args_lp = SimpleNamespace(mtp_step=0, enable_prompt_logprobs=True)
    states_lp = DeepseekV41TpPartModel.create_bounded_att_states(
        model_config=model_config,
        args=args_lp,
        model_logical_layer_ids=tuple(range(40)),
        request_capacity=4,
        device="cpu",
    )
    swa_lp = next(s for s in states_lp if isinstance(s, FP8E8M0SlidingWindowState))
    assert swa_lp.config.checkpoint_layer_count is None
    assert swa_lp.config.effective_checkpoint_layer_count == 40
