import pytest
import torch
import torch.nn.functional as F

from lightllm.models.qwen4_moe.layer_weights.pre_and_post_layer_weight import Qwen4MoeLMHeadWeight
from lightllm.models.qwen4_moe.triton_kernel.hyper_connection import project_and_mix
from lightllm.models.qwen4_moe.vision import Qwen4MoeVisionTransformer
from .helpers import checkpoint, load_checkpoint, make_model, qwen4_config, qwen4_weight_environment

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def test_streamed_checkpoint_preserves_gdn_and_indexer_projections(config, weight_environment):
    torch.manual_seed(737)
    model = make_model(config, weight_environment)
    gdn, qsa = model.trans_layers_weight
    gdn_source, qsa_source = checkpoint(config, 0), checkpoint(config, 1)
    load_checkpoint(gdn, gdn_source)
    load_checkpoint(qsa, qsa_source)

    hidden = torch.randn(3, config["hidden_size"], device="cuda", dtype=torch.bfloat16)
    prefix = "model.language_model.layers.0.linear_attn"
    expected = torch.cat(
        [F.linear(hidden, gdn_source[f"{prefix}.in_proj_{name}.weight"].cuda()) for name in ("qkv", "z", "b", "a")],
        dim=-1,
    )
    torch.testing.assert_close(gdn.linear_in_proj.mm(hidden), expected, atol=0, rtol=0)
    table = torch.cat([value for name, value in gdn_source.items() if ".ngram_embedding.shard_" in name])
    torch.testing.assert_close(gdn.ngram_embedding.weight, table.cuda(), atol=0, rtol=0)
    assert gdn.linear_norm.round_before_gate and gdn.linear_norm.gate_type == "sigmoid"

    prefix = "model.language_model.layers.1.self_attn.indexer"
    angle = torch.randn(3, 2, device="cuda").repeat(1, 2)
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
    query, keys = model.layers_infer[1].indexer.project(hidden, cos, sin, qsa)
    projected = F.linear(hidden, qsa_source[f"{prefix}.index_qk_proj.weight"].cuda())
    raw = projected[:, : -keys.shape[-1]].view_as(query).float()
    norm = qsa_source[f"{prefix}.q_layernorm.weight"].cuda().float()
    expected = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + config["rms_norm_eps"]) * (1 + norm)
    expected = expected.bfloat16()
    left, right = expected[..., :4].chunk(2, dim=-1)
    expected[..., :4] = expected[..., :4] * cos[:, None] + torch.cat((-right, left), -1) * sin[:, None]
    torch.testing.assert_close(query, expected, atol=0.008, rtol=0.008)
    torch.testing.assert_close(keys, projected[:, -keys.shape[-1] :], atol=0, rtol=0)


@pytest.mark.parametrize("hidden, rank", [(2560, 320), (2048, 256)])
def test_hyper_connection_keeps_decode_and_prefill_batch_invariant(hidden, rank):
    torch.manual_seed(701)
    branches = 4
    width = branches * hidden

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    residual = rand(65, width)
    down, up, inject = rand(rank, width) * 0.005, rand(width, rank) * 0.05, rand(branches, width) * 0.005
    mixed, gates = project_and_mix(residual, down, up, branches, inject)
    single = project_and_mix(residual[:1], down, up, branches, inject)
    torch.testing.assert_close((mixed[:1], gates[:1]), single, atol=0, rtol=0)
    window = project_and_mix(residual[:8], down, up, branches, inject)
    torch.testing.assert_close((mixed[:8], gates[:8]), window, atol=0, rtol=0)

    low = F.silu(F.linear(residual.double(), down.double()).bfloat16() / branches)
    weights = F.linear(low.double(), up.double()).bfloat16().sigmoid()
    expected = (residual * weights).view(-1, branches, hidden).mean(1)
    injection = 2 * (F.linear(residual.double(), inject.double()).bfloat16() / branches).sigmoid()
    torch.testing.assert_close(mixed, expected, atol=0.002, rtol=0.008)
    torch.testing.assert_close(gates, injection, atol=0.002, rtol=0.008)


def test_lm_head_preserves_accumulation_when_padding(runtime_start_args):
    torch.manual_seed(3107)
    head = Qwen4MoeLMHeadWeight(2560, 62080, "head.weight", torch.bfloat16)
    head.weight.normal_(std=0.02)
    hidden = torch.randn(3, 2560, device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([head(row[:, None]) for row in hidden], dim=1)
    out = torch.empty(62080, 6, device="cuda", dtype=hidden.dtype)[:, ::2]
    assert head(hidden.T, out=out) is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@torch.no_grad()
def test_vision_interpolation_and_packed_frames(monkeypatch, runtime_start_args):
    from lightllm.common.basemodel.attention_vit.create_utils import get_vit_att_backend_class
    from lightllm.server import visualserver

    monkeypatch.setattr(visualserver, "VIT_ATTN_BACKEND", get_vit_att_backend_class("sdpa"))
    config = dict(
        depth=2,
        hidden_size=32,
        out_hidden_size=16,
        intermediate_size=48,
        num_heads=4,
        hidden_act="gelu_pytorch_tanh",
        in_channels=3,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=16,
    )
    dtype = torch.bfloat16
    model = Qwen4MoeVisionTransformer({"data_type": dtype}, **config).eval().to(device="cuda", dtype=dtype)
    grid = torch.tensor([[1, 4, 6], [2, 2, 4]], device="cuda")
    pixels = torch.randn(40, 24, device="cuda", dtype=dtype)
    table = model.pos_embed.weight.float().T.reshape(1, 32, 4, 4)
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, 4, device="cuda"), torch.linspace(-1, 1, 6, device="cuda"), indexing="ij"
    )
    sampled = F.grid_sample(table, torch.stack((xs, ys), -1)[None], align_corners=True)[0].permute(1, 2, 0)
    expected_positions = sampled.reshape(2, 2, 3, 2, 32).transpose(1, 2).reshape(24, 32).to(dtype)
    torch.testing.assert_close(model.fast_pos_embed_interpolate(grid[:1]), expected_positions, atol=0.016, rtol=0.016)
    packed, _ = model(pixels, grid)
    split = torch.cat([model(patches, part)[0] for patches, part in zip(pixels.split([24, 16]), grid.split(1))])
    assert packed.shape == (10, 16)
    torch.testing.assert_close(packed, split, atol=0.016, rtol=0.016)
