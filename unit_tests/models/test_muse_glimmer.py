from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lightllm.models.muse_glimmer.model import MuseLayer, MusePostLayer, rms
from lightllm.models.muse_glimmer.vision import MuseTokenizer
from lightllm.models.llama.layer_infer.post_layer_infer import LlamaPostLayerInfer
from lightllm.utils.error_utils import InvalidRequestError


def test_image_positions():
    tok = MuseTokenizer.__new__(MuseTokenizer)
    tok.patch, tok.start, tok.end = 4, 5, 6
    a, b = SimpleNamespace(token_id=21, token_num=2), SimpleNamespace(token_id=30, token_num=1)
    ids = tok.expand_multimodal_token_ids(
        prompt_ids=np.array([3, 4, 4, 7]), multimodal_params=SimpleNamespace(images=[a, b])
    )
    assert ids.tolist() == [3, 5, 21, 22, 6, 5, 30, 6, 7]
    assert (a.start_idx, b.start_idx) == (2, 6)
    with pytest.raises(InvalidRequestError):
        tok.expand_multimodal_token_ids(prompt_ids=np.array([4]), multimodal_params=SimpleNamespace(images=[a, b]))


def test_centered_norm_and_softcap(monkeypatch):
    x = torch.tensor([[3.0, -4.0]])
    torch.testing.assert_close(
        rms(x=x, eps=1e-5, offset=torch.tensor([1.0, -1.0])),
        torch.nn.functional.rms_norm(x, (2,), weight=torch.tensor([2.0, 0.0]), eps=1e-5),
    )
    monkeypatch.setattr(LlamaPostLayerInfer, "_project_local_logits", lambda self, **kwargs: x.clone())
    post = MusePostLayer.__new__(MusePostLayer)
    post.network_config_ = dict(final_logit_softcapping=20.0, output_multiplier=0.25)
    got = post._project_local_logits(hidden=x, token_num=1, layer_weight=None, infer_state=None)
    torch.testing.assert_close(got, 20 * torch.tanh(x / 80))


@pytest.mark.parametrize("local", [True, False])
@torch.inference_mode()
def test_layer_matches_transformers(local: bool):
    hf = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    torch.manual_seed(37)
    cfg = hf.MuseGlimmerTextConfig(
        hidden_size=64,
        intermediate_size=128,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        layer_types=["sliding_attention" if local else "full_attention"],
        layer_rope_theta=[500000 if local else 0],
        sliding_window=3,
    )
    cfg._attn_implementation = "eager"
    ref = hf.MuseGlimmerTextDecoderLayer(config=cfg, layer_idx=0).eval()
    w = SimpleNamespace(**dict(ref.named_children()))
    layer = MuseLayer.__new__(MuseLayer)
    layer.network_config_ = cfg.to_dict()
    layer.layer_num_ = 0
    layer.eps_ = cfg.rms_norm_eps
    layer.tp_q_head_num_, layer.tp_k_head_num_, layer.head_dim_ = 4, 2, 16
    layer._tpsp_allgather = lambda input, infer_state: input
    layer._get_o = lambda input, **kwargs: ref.self_attn.o_proj(input)
    layer._ffn = lambda input, **kwargs: ref.mlp(input)
    w.att_gate = SimpleNamespace(mm=lambda input_tensor: ref.self_attn.gate_proj(input_tensor))
    w.q_proj = SimpleNamespace(mm=lambda input_tensor: ref.self_attn.q_proj(input_tensor))
    w.kv_proj = SimpleNamespace(
        mm=lambda input_tensor: torch.cat([ref.self_attn.k_proj(input_tensor), ref.self_attn.v_proj(input_tensor)], -1)
    )
    x = torch.randn(1, 6, 64)
    positions = torch.arange(6)[None]
    angle = positions[..., None] * torch.randn(8).repeat(2)
    pe = (angle.cos(), angle.sin()) if local else None

    def rotate(pos, q, k):
        a, b = hf.apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], pe[0][:, pos], pe[1][:, pos])
        q.copy_(a[0].transpose(0, 1))
        k.copy_(b[0].transpose(0, 1))

    layer.rope = rotate
    dist = positions.T - positions
    mask = torch.zeros(6, 6).masked_fill((dist < 0) | ((dist >= 3) & local), float("-inf"))
    expected = ref(hidden_states=x, position_embeddings=pe, attention_mask=mask[None, None])
    cache = []
    layer._post_cache_kv = lambda cache_kv, **kwargs: cache.append(cache_kv)

    def attention(q, **kwargs):
        k, v = torch.cat(cache).chunk(2, dim=1)
        n = len(k)
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask[n - len(q) : n, :n], enable_gqa=True
        )
        return out.transpose(0, 1).contiguous()

    layer._gqa_attention = attention
    outputs = []
    for i, j in [(0, 4), (4, 5), (5, 6)]:
        state = SimpleNamespace(position_ids=positions[0, i:j], is_prefill=i == 0)
        outputs.append(layer.context_forward(input_embdings=x[0, i:j].clone(), infer_state=state, layer_weight=w))
    torch.testing.assert_close(torch.cat(outputs), expected[0], atol=2e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cached_logits(runtime_start_args, kv_allocator_environment, monkeypatch, tmp_path):
    import json
    from lightllm.common.attention.backend.manager import AttentionBackendManager
    from lightllm.common.attention.state import AttentionStateManager
    from lightllm.common.req_manager import ReqManager
    from lightllm.models import get_model_class
    from lightllm.utils.envs_utils import get_env_start_args
    from unit_tests.models.qwen4_moe.helpers import make_state

    torch.manual_seed(42)
    for name in ("LIGHTLLM_DP_SIZE", "LIGHTLLM_GLOBAL_WORLD_SIZE"):
        monkeypatch.setenv(name, "1")
    args = get_env_start_args()
    args.model_dir = str(tmp_path)
    args.data_type = "bfloat16"
    args.disable_cudagraph = True
    args.disable_dynamic_prompt_cache = True
    hf = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    cfg = hf.MuseGlimmerTextConfig(
        hidden_size=128,
        intermediate_size=256,
        head_dim=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        vocab_size=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        layer_rope_theta=[500000, 0],
        sliding_window=8,
        max_position_embeddings=64,
    )
    cfg._attn_implementation = "eager"
    ref = hf.MuseGlimmerTextModel(cfg).cuda().bfloat16().eval()
    raw = dict(
        model_type="muse_glimmer", architectures=["MuseGlimmerForConditionalGeneration"], text_config=cfg.to_dict()
    )
    model_cls = get_model_class(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    weights = {"model.language_model." + name: value.clone() for name, value in ref.state_dict().items()}
    head = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    weights["lm_head.weight"] = head
    model = model_cls(
        kvargs=dict(
            run_mode="normal",
            weight_dir=str(tmp_path),
            max_total_token_num=64,
            batch_max_tokens=32,
            max_req_num=4,
            max_seq_length=64,
            disable_cudagraph=True,
            weight_dict=weights,
        )
    )
    req = ReqManager(4, 16)
    manager = AttentionStateManager(request_capacity=5)
    backends = AttentionBackendManager()
    model.bind_req_manager(req)
    model.bind_att_manager(att_state_manager=manager, attention_backend_manager=backends)
    model.prepare_attention_states()
    manager.finish_state_registration()
    manager.allocate_storage(64, args.page_size, 8, device="cuda")
    req.bind_hold_page(manager.full_att_allocator.hold_token_indices)
    req.req_to_token_indexs[:4, :16] = torch.arange(64, device="cuda", dtype=torch.int32).view(4, 16)
    model.bind_shared_workspace()
    model._init_att_backend()
    backends.finish_backend_registration()
    backends.init_shared_workspace()
    first = list(range(1, 13))
    second = [13, 14, 15, 16, 17]
    model._prefill_forward((make_state(model, [0, 1], [12, 5], first + second, prefix=[0, 0]),))
    decoded = model._decode_forward((make_state(model, [1, 0], [6, 13], [18, 19]),))[0].logits.clone()
    fresh = model._prefill_forward((make_state(model, [2, 3], [13, 6], first + [19] + second + [18], prefix=[0, 0]),))[
        0
    ].logits.clone()
    assert decoded.shape == (2, 256) and torch.isfinite(decoded).all()
    torch.testing.assert_close(decoded, fresh.flip(0), atol=0.015, rtol=0.015)
    manager.get_state.cache_clear()
    for actual, seq in zip(decoded, [second + [18], first + [19]]):
        hidden = ref(input_ids=torch.tensor([seq], device="cuda"), use_cache=False).last_hidden_state[0, -1]
        logits = torch.nn.functional.linear(hidden, head).float() * cfg.output_multiplier
        expected = cfg.final_logit_softcapping * torch.tanh(logits / cfg.final_logit_softcapping)
        assert torch.nn.functional.cosine_similarity(actual.float(), expected, dim=0) > 0.999
