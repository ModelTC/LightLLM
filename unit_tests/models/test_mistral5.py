from types import SimpleNamespace
import numpy as np
import pytest
import torch

from lightllm.models.mistral5.prepare import normalize
from lightllm.models.mistral5.ops import unpack_mxfp4, delta_product


def config():
    return normalize(
        params=dict(
            hybrid_layer_pattern="M-*E",
            n_layers=4,
            n_kv_heads=1,
            nope="nope",
            dim=128,
            n_heads=2,
            head_dim=64,
            norm_eps=1e-5,
            vocab_size=256,
            max_position_embeddings=64,
            vision_encoder={},
            converted=dict(PackMxfp4RoutedExperts=True),
            moe=dict(shortcut_moe_pos1=True, num_experts=2, num_experts_per_tok=2, routed_scale=3.16),
            residual=dict(wide_residual=dict(num_residuals=3, retention=dict(max_forget=0.01))),
            squared_relu_tanh_clamp_scale=8.0,
            gdp=dict(n_v_heads=2, num_householder=3, conv_kernel_size=4),
            dsa=dict(head_dim=64, n_heads=2, norm_eps=1e-6, topk=3),
        )
    )


def checkpoint():
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16) * 0.06

    weights = {
        "tok_embeddings.weight": rand(256, 128),
        "output.weight": rand(256, 128),
        "norm.weight": torch.ones(128),
        "wide_residual_readout.read_logit": rand(3),
    }
    for i, kind in enumerate("M-*"):
        base = f"layers.{i}."
        for conn in ["attention", "ffn"] if kind == "*" else ["ffn" if kind == "-" else "attention"]:
            weights[base + conn + "_norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
            for name in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                weights[base + conn + "_connection." + name] = rand(3)
        if kind == "-":
            weights[base + "ffn.ffn.w1.weight"] = rand(256, 128)
            weights[base + "ffn.ffn.w2.weight"] = rand(128, 256)
            continue
        att = base + "attention."
        weights[att + "wo.weight"] = rand(128, 128)
        for name, dim in zip("qkv", [128, 384, 384] if kind == "M" else [128, 64, 64]):
            weights[att + "w" + name + ".weight"] = rand(dim, 128)
            if kind == "M":
                weights[att + name + "_conv1d.weight"] = rand(dim, 4) * 8
        if kind == "M":
            for key, shape in {
                "decay.A_log": (2,),
                "decay.dt_bias": (2,),
                "w_decay.weight": (2, 128),
                "w_beta.weight": (6, 128),
                "wo_gate.weight": (128, 128),
                "o_norm.weight": (128,),
            }.items():
                weights[att + key] = rand(*shape)
            continue
        for key, shape in {
            "wq_b.weight": (128, 128),
            "wk.weight": (64, 128),
            "weights_proj.weight": (2, 128),
            "q_input_norm.weight": (128,),
            "q_input_norm.bias": (128,),
            "k_norm.weight": (64,),
            "k_norm.bias": (64,),
        }.items():
            weights[att + "indexer." + key] = rand(*shape)
        for key, shape in {
            "shared_experts.w1.weight": (256, 128),
            "shared_experts.w2.weight": (128, 256),
            "gate.weight": (2, 128),
            "router_biases": (2,),
            "shortcut_moe_reader.read_logit": (3,),
            "shortcut_moe_pre_norm.weight": (128,),
            "routed_expert_down_proj.weight": (64, 128),
            "routed_expert_up_proj.weight": (128, 64),
            "routed_expert_norm.weight": (64,),
        }.items():
            weights[base + key] = rand(*shape)
        for expert in range(2):
            for name in ("w1", "w2"):
                key = base + f"experts.{expert}.{name}"
                weights[key + ".weight"] = torch.randint(0, 256, (64, 32), dtype=torch.uint8)
                weights[key + ".weight_scale"] = torch.full((64, 2), 122, dtype=torch.uint8)
    return weights


def test_fp4_nibbles_and_scales():
    packed = torch.tensor([[0xF1] * 16 + [0x27] * 16], dtype=torch.uint8)
    actual = unpack_mxfp4(packed=packed, scales=torch.tensor([[128, 126]], dtype=torch.uint8))
    torch.testing.assert_close(actual.float(), torch.tensor([[1.0, -12.0] * 16 + [3.0, 0.5] * 16]))


def test_delta_product_chunked():
    w = {k.removeprefix("layers.0."): v for k, v in checkpoint().items()}
    x = torch.randn(7, 128, dtype=torch.bfloat16)
    params = config()["params"]
    state = {}
    actual = torch.cat([delta_product(x=chunk, w=w, params=params, history=state) for chunk in x.split([3, 3, 1])])
    torch.testing.assert_close(actual, delta_product(x=x, w=w, params=params, history={}))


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
    raw = config()
    model_cls = get_model_class(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    weights = checkpoint()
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
    # Slot 0 used to belong to a longer request. Reuse it with a different chunk boundary.
    model._prefill_forward((make_state(model, [0], [3], second[:3], prefix=[0]),))
    replay = model._prefill_forward((make_state(model, [0], [6], second[3:] + [18], prefix=[3]),))[0].logits.clone()
    torch.testing.assert_close(replay[0], decoded[0], atol=0.015, rtol=0.015)
    manager.get_state.cache_clear()


def test_mxfp8_scale():
    from lightllm.models.mistral5.ops import mxfp8

    x = torch.tensor([[1.0625] * 32 + [1024.0] * 32], dtype=torch.bfloat16)
    actual = mxfp8(x=x, scale=torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(actual.float(), torch.tensor([[1.0] * 32 + [896.0] * 32]))
    torch.testing.assert_close(mxfp8(x=x).float(), torch.tensor([[1.0] * 32 + [1024.0] * 32]))


def test_image_grid():
    pytest.importorskip("mistral_common")
    from lightllm.models.mistral5.vision import NanoTokenizer

    tok = NanoTokenizer.__new__(NanoTokenizer)
    tok.encoder = SimpleNamespace(
        special_ids=SimpleNamespace(img=10, img_break=12, img_end=13),
        image_config=SimpleNamespace(image_patch_size=14, spatial_merge_size=2, max_image_size=1540),
    )
    a = SimpleNamespace(image_w=37, image_h=52, token_id=100, token_num=4)
    b = SimpleNamespace(image_w=1, image_h=2, token_id=200, token_num=1)
    result = tok.expand_multimodal_token_ids(
        prompt_ids=np.array([5, 10, 13, 6, 10, 13]), multimodal_params=SimpleNamespace(images=[a, b])
    )
    assert result.tolist() == [5, 100, 101, 12, 102, 103, 13, 6, 200, 13]
    assert (a.start_idx, b.start_idx) == (1, 8)
