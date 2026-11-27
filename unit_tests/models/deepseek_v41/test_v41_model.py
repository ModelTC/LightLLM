from types import SimpleNamespace

import pytest
import torch

from lightllm.common.basemodel.triton_kernel.norm.rmsnorm import rmsnorm_forward
from lightllm.models.deepseek_v41.triton_kernel.attention import (
    pool_and_norm_pairs,
    destindex_copy_kv_dsv41,
)
from lightllm.common.state_cache_manager.deepseek4 import DeepseekV4CacheConfig
from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_q_indexer_rope_quant
from lightllm.models.deepseek_v4.triton_kernel.cache_io import get_compressed_kv_buffer
from lightllm.models.deepseek_v4.triton_kernel.destindex_copy_indexer_k import destindex_copy_indexer_k

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key in (
        "GLOBAL_RANK",
        "CURRENT_RANK_IN_DP",
        "CURRENT_DEVICE_ID",
        "CURRENT_RANK_IN_NODE",
        "GLOBAL_DP_RANK",
        "DP_RANK_IN_NODE",
    ):
        monkeypatch.setenv("LIGHTLLM_" + key, "0")
    for key in ("GLOBAL_WORLD_SIZE", "DP_WORLD_SIZE", "NODE_WORLD_SIZE", "DP_SIZE"):
        monkeypatch.setenv("LIGHTLLM_" + key, "1")
    torch.manual_seed(410)


def test_config_flattens_text_without_losing_model_identity(tmp_path):
    import json
    from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel
    from lightllm.utils.config_utils import get_config_json, get_hidden_size
    from lightllm.models.registry import ModelRegistry

    assert ModelRegistry.get_model_class({"model_type": "deepseek_v41"}) is DeepseekV41TpPartModel
    assert DeepseekV41TpPartModel.__module__ == "lightllm.models.deepseek_v41.model"

    config = {
        "model_type": "deepseek_v41",
        "text_config": {"model_type": "deepseek_v41_text", "hidden_size": 5120},
        "vision_config": {"hidden_size": 1024},
        "quantization_config": {"expert_dtype": "fp4"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert get_config_json(str(tmp_path)) == config
    assert get_hidden_size(str(tmp_path)) == 5120
    model = DeepseekV41TpPartModel.__new__(DeepseekV41TpPartModel)
    model.weight_dir_ = str(tmp_path)
    model.finetune_config = None
    model._init_config()
    config = model.config
    assert config["model_type"] == "deepseek_v41"
    assert config["hidden_size"] == 5120
    assert config["expert_dtype"] == "fp4"
    assert config["n_embd"] == 5120


@pytest.mark.parametrize("expert_dtype", [None, "fp4"])
@pytest.mark.parametrize(
    "sm100,enable_ep_moe,expected",
    [
        (False, False, "mxfp4w4a16-b32-marlin"),
        (True, False, "mxfp4w4a16-b32-marlin"),
        (True, True, "fp4fp8-b32-deepgemm"),
    ],
)
def test_v41_mxfp4_uses_quant_selector(monkeypatch, expert_dtype, sm100, enable_ep_moe, expected):
    from lightllm.common import quantization
    from lightllm.common.quantization import Quantcfg

    config = dict(
        model_type="deepseek_v41",
        n_layer=2,
        expert_dtype="fp4",
        quantization_config=dict(quant_method="fp8", weight_block_size=[32, 32]),
    )
    monkeypatch.setattr(quantization, "is_sm100_gpu", lambda: sm100)
    quant = Quantcfg(config, expert_dtype=expert_dtype, enable_ep_moe=enable_ep_moe)
    assert quant.get_quant_method(0, "fused_moe").method_name == expected
    assert quant.get_quant_method(0, "wq_a").method_name == "fp8w8a8-b32-triton"


@pytest.mark.parametrize("mtp_mode", [None, "dspark"])
@pytest.mark.parametrize("nested", [False, True])
def test_fp8_history_capacity_counts_shared_sources_and_indexer_scales(monkeypatch, mtp_mode, nested):
    from lightllm.utils import envs_utils

    monkeypatch.setattr(envs_utils, "get_added_mtp_kv_layer_num", lambda: 3)
    model_config = dict(
        model_type="deepseek_v41",
        num_hidden_layers=40,
        compress_ratios=[0, 0, *([2] * 18), *([1] * 19), 0],
        kv_source_layer_ids=[2, 8, 14, 20],
        head_dim=512,
        index_head_dim=128,
        sliding_window=128,
        qk_rope_head_dim=64,
    )
    if nested:
        model_config = dict(model_type="deepseek_v41", text_config=model_config)
    config = DeepseekV4CacheConfig.from_model_config(model_config, SimpleNamespace(mtp_mode=mtp_mode))
    from transformers.configuration_utils import PretrainedConfig
    from lightllm.common.state_cache_manager import get_hybrid_cache_config

    monkeypatch.setattr(
        envs_utils, "get_env_start_args", lambda: SimpleNamespace(model_dir="unused", mtp_mode=mtp_mode)
    )
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", lambda *a, **kw: (model_config, {}))
    assert get_hybrid_cache_config() == config
    assert config.layer_num == (43 if mtp_mode == "dspark" else 40)
    assert config.compress_rates[40:] == ((0, 0, 0) if mtp_mode == "dspark" else ())
    assert config.indexer_bytes == 132
    assert config.compressed_kv_slot_bytes == (360, 360, 360, 720)
    assert sum(config.compressed_kv_slot_bytes) == 1800
    assert config.layer_to_compressed_kv_idx[38] == config.layer_to_compressed_kv_idx[20]


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("served_length", [262144 + 31, 1048576 + 31])
def test_rope_served_capacity_preserves_yarn_and_mtp_boundary(model_type, served_length):
    from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel

    config = dict(
        model_type=model_type,
        qk_rope_head_dim=64,
        rope_theta=10000,
        compress_rope_theta=160000,
        max_position_embeddings=1048576,
        rope_scaling=dict(rope_type="yarn", factor=None, original_max_position_embeddings=65536),
    )
    full = SimpleNamespace(config=config, max_seq_length=max(served_length, 1048576), layers_infer=[])
    served = SimpleNamespace(config=config, max_seq_length=served_length, layers_infer=[])
    DeepseekV4TpPartModel._init_to_get_rotary(full)
    DeepseekV4TpPartModel._init_to_get_rotary(served)
    positions = torch.tensor([0, 127, 65535, served_length - 1], device="cuda")
    for name in ("_freqs_cis_sliding", "_freqs_cis_compress"):
        actual, reference = getattr(served, name), getattr(full, name)
        assert actual.shape[0] == served_length
        torch.testing.assert_close(actual[positions], reference[positions], rtol=0, atol=0)


def _rope_reference(x, freqs, positions):
    rotated = x.clone()
    tail = torch.view_as_complex(x[..., -64:].float().unflatten(-1, (-1, 2)))
    frequency = freqs[positions.long()]
    if x.ndim == 3:
        frequency = frequency[:, None, :]
    rotated[..., -64:] = torch.view_as_real(tail * frequency).flatten(-2).bfloat16()
    return rotated


def _indexer_fp8_reference(x, round_scale_to_power_of_two=False):
    values = x.float()
    scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
    if round_scale_to_power_of_two:
        scale = scale.log2().ceil().exp2()
    return (values / scale).to(torch.float8_e4m3fn).float() * scale


def _assert_native_fp8_gemm_accuracy(actual, expected):
    # Hopper FP8 WGMMA accumulates with less precision than the former FP16 fallback.
    # Bound its error against an FP64 product of the decoded quantized inputs.
    expected = expected.double()
    error = actual.double() - expected
    assert error.norm() <= 1e-4 * expected.norm()
    assert error.abs().max() <= 1e-3 * expected.square().mean().sqrt()


@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("heads", [1, 32])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("round_scale_to_power_of_two", [False, True])
def test_indexer_fp8_rope_matches_reference(tokens, heads, position_dtype, round_scale_to_power_of_two):
    x = torch.randn((tokens, heads, 128), device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    angles = torch.randn((32, 32), device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    positions = torch.randint(0, 32, (tokens,), dtype=position_dtype, device="cuda")
    weights = torch.ones(tokens, heads, device="cuda")
    q, scale = fused_q_indexer_rope_quant(
        x, weights, 1.0, freqs, positions, apply_hadamard=False, round_scale_to_power_of_two=round_scale_to_power_of_two
    )
    assert q.dtype == torch.float8_e4m3fn
    assert q.shape == x.shape
    expected = _indexer_fp8_reference(_rope_reference(x, freqs, positions), round_scale_to_power_of_two)
    torch.testing.assert_close(q.float() * scale, expected, atol=0, rtol=1e-6)


@pytest.mark.parametrize("ratio", [1, 2])
def test_indexer_k_fused_rms_norm_preserves_packed_cache(ratio):
    rows = 384
    eps = 1e-6
    page_size = 256 // ratio
    page_bytes = page_size * (128 + 4)
    reference = torch.full((2, page_bytes + 256), 165, dtype=torch.uint8, device="cuda")
    fused = reference.clone()
    key = torch.randn((rows, 128), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((128,), dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(rows, device="cuda")
    slots = positions.int()
    slots[::17] = -1
    angles = torch.randn((rows, 32), device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)

    def write_fused():
        destindex_copy_indexer_k(
            key,
            slots,
            positions,
            fused[:, 256:],
            page_size,
            ratio,
            freqs,
            True,
            rms_norm_weight=weight,
            rms_norm_eps=eps,
        )

    write_fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write_fused()

    key.normal_()
    fused.fill_(165)
    graph.replay()
    destindex_copy_indexer_k(
        rmsnorm_forward(key, weight, eps), slots, positions, reference[:, 256:], page_size, ratio, freqs, True
    )
    torch.testing.assert_close(fused, reference, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 17, 513])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("runtime_tail", [False, True])
@pytest.mark.parametrize("eps", [1e-6, 1e-20])
def test_swa_fused_norm_rope_fp8_scatter_matches_reference(tokens, position_dtype, runtime_tail, eps):
    from lightllm.common.req_manager.deepseek4 import DeepseekV4ReqManager
    from lightllm.models.deepseek_v4.triton_kernel.cache_io import view_swa_kv

    raw = torch.randn(tokens, 640, device="cuda", dtype=torch.bfloat16)
    kv = raw[:, 128:]
    kv[0].zero_()
    weight = torch.randn(512, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(1024, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    positions = torch.randint(0, 1024, (tokens,), device="cuda", dtype=position_dtype)
    config = DeepseekV4CacheConfig((0,), head_dim=512, rope_head_dim=64, indexer_head_dim=128, sliding_window=128)
    pages = (tokens + 127) // 128
    slots = torch.randperm(pages * 128, device="cuda")[:tokens].int()
    runtime = None
    if runtime_tail:
        runtime = torch.randperm(pages * 128, device="cuda")[:tokens].int() + pages * 128
        runtime[::3] = -1
    requests = DeepseekV4ReqManager.__new__(DeepseekV4ReqManager)
    requests.cache_config = config
    requests.req_to_swa = torch.full(
        (1, pages * (2 if runtime_tail else 1) * 128, config.swa_slot_bytes),
        165,
        dtype=torch.uint8,
        device="cuda",
    )
    expected = torch.full_like(view_swa_kv(requests.req_to_swa[0], config), 165)
    # Reference the former separate RMSNorm/RoPE path and independently build its packed bytes.
    normalized = rmsnorm_forward(kv, weight, eps)
    normalized = _rope_reference(normalized, freqs, positions)
    groups = normalized[:, :448].float().reshape(tokens, 7, 64)
    raw_scale = groups.abs().amax(-1).clamp_min(1e-4) / 448
    bits = raw_scale.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).int()
    scale64 = torch.exp2(exponent.float() - 127)
    fp8 = (groups / scale64[..., None]).to(torch.float8_e4m3fn).reshape(tokens, 448)
    data = torch.cat((fp8.view(torch.uint8), normalized[:, 448:].contiguous().view(torch.uint8)), dim=-1)
    for targets in (slots, runtime) if runtime_tail else (slots,):
        valid = targets >= 0
        page, offset = targets[valid].long() // 128, targets[valid].long() % 128
        expected[page[:, None], offset[:, None] * 576 + torch.arange(576, device="cuda")] = data[valid]
        expected[page[:, None], 128 * 576 + offset[:, None] * 8 + torch.arange(7, device="cuda")] = exponent[
            valid
        ].byte()
    from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_kv_norm_rope_to_swa

    fused_kv_norm_rope_to_swa(
        kv,
        weight,
        eps,
        freqs,
        positions,
        slots,
        view_swa_kv(requests.req_to_swa[0], config),
        128,
        swa_runtime_write_slots=runtime,
        req_to_swa=requests.req_to_swa[0],
        bf16_rounding=True,
    )
    torch.testing.assert_close(view_swa_kv(requests.req_to_swa[0], config), expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [1, 17, 513])
@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_q_rope_writes_padded_buffer_without_per_head_norm(tokens, heads, position_dtype):
    from lightllm.models.deepseek_v4.triton_kernel.norm_rope import fused_q_norm_rope

    q = (torch.randn(tokens, heads + 2, 512, device="cuda", dtype=torch.bfloat16) * 3)[:, :heads]
    angles = torch.randn(1024, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    positions = torch.randint(0, 1024, (tokens,), device="cuda", dtype=position_dtype)
    reference = _rope_reference(q, freqs, positions)
    padded = torch.full((tokens, 64, 512), 42, device="cuda", dtype=torch.bfloat16)
    expected = padded.clone()
    expected[:, :heads] = reference
    fused_q_norm_rope(q, padded[:, :heads], 1e-20, freqs, positions, apply_norm=False)
    torch.testing.assert_close(padded[:, :heads, :448], expected[:, :heads, :448], atol=0, rtol=0)
    torch.testing.assert_close(padded[:, heads:], expected[:, heads:], atol=0, rtol=0)
    # RoPE kernels can choose different FP32 FMA order at BF16 rounding boundaries.
    torch.testing.assert_close(padded[:, :heads, 448:], expected[:, :heads, 448:], atol=0.015625, rtol=0.01)
    fused_q_norm_rope(q, q, 1e-20, freqs, positions, apply_norm=False)
    torch.testing.assert_close(q, padded[:, :heads], atol=0, rtol=0)


def test_pure_swa_uses_base_rope_while_compressed_attention_keeps_yarn():
    from lightllm.models.deepseek_v4.model import DeepseekV4TpPartModel
    from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel

    config = dict(
        qk_rope_head_dim=64,
        max_position_embeddings=32,
        rope_theta=10000,
        compress_rope_theta=160000,
        rope_scaling=dict(rope_type="yarn", factor=16, original_max_position_embeddings=16, beta_fast=32, beta_slow=1),
    )
    models = []
    for cls, model_type in ((DeepseekV4TpPartModel, "deepseek_v4"), (DeepseekV41TpPartModel, "deepseek_v41")):
        model = cls.__new__(cls)
        model.config, model.max_seq_length = dict(config, model_type=model_type), 32
        model.layers_infer = [SimpleNamespace(compress_ratio=ratio, index_infer=SimpleNamespace()) for ratio in (0, 2)]
        model._init_to_get_rotary()
        models.append(model)
    base, actual = models
    angles = torch.outer(
        torch.arange(32, device="cuda", dtype=torch.float32),
        1.0 / 10000 ** (torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64),
    )
    torch.testing.assert_close(actual._freqs_cis_sliding, torch.complex(angles.cos(), angles.sin()))
    torch.testing.assert_close(actual._freqs_cis_compress, base._freqs_cis_compress)
    torch.testing.assert_close(actual._freqs_cis_sliding, base._freqs_cis_sliding)
    assert actual.layers_infer[0].freqs_cis is actual._freqs_cis_sliding


@pytest.mark.parametrize("split", [1, 3, 5])
def test_c2_carries_partial_groups_across_chunk_boundaries(split):
    kv, scores = torch.randn(7, 1024, device="cuda").split(512, -1)
    positions = torch.arange(7, dtype=torch.int32, device="cuda")
    req = torch.zeros(7, dtype=torch.int32, device="cuda")
    state = torch.zeros(2, 4, 2, 512, device="cuda")
    weight = torch.rand(512, dtype=torch.bfloat16, device="cuda")
    eps = 1e-6
    first = pool_and_norm_pairs(kv[:split], scores[:split], req[:split], positions[:split], state, 1, weight, eps)
    second = pool_and_norm_pairs(kv[split:], scores[split:], req[split:], positions[split:], state, 1, weight, eps)
    output = torch.cat((first, second))
    assert output[::2].count_nonzero() == 0
    actual = output[1::2]
    expected = (kv[:6].view(3, 2, 512) * scores[:6].view(3, 2, 512).softmax(1)).sum(1).bfloat16()
    torch.testing.assert_close(actual, rmsnorm_forward(expected, weight, eps), atol=0.015625, rtol=0.008)
    torch.testing.assert_close(state[0, 6 % 4, 0], kv[-1])
    torch.testing.assert_close(state[0, 6 % 4, 1], scores[-1])


def test_c2_does_not_cross_request_boundaries_or_commit_hold():
    kv = torch.randn(4, 512, device="cuda")
    scores = torch.randn_like(kv)
    state = torch.randn(3, 4, 2, 512, device="cuda")
    previous = state.clone()
    req = torch.tensor([0, 0, 1, 2], dtype=torch.int32, device="cuda")
    pos = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device="cuda")
    weight = torch.rand(512, dtype=torch.bfloat16, device="cuda")
    eps = 1e-6
    out = pool_and_norm_pairs(kv, scores, req, pos, state, 2, weight, eps)
    expected = previous[1, 0, 0] + (kv[2] - previous[1, 0, 0]) * torch.sigmoid(scores[2] - previous[1, 0, 1])
    torch.testing.assert_close(
        out[2], rmsnorm_forward(expected.bfloat16()[None], weight, eps)[0], atol=0.015625, rtol=0.008
    )
    torch.testing.assert_close(state[2], previous[2])


@pytest.mark.parametrize("state_slots", [7, 8])
@pytest.mark.parametrize("start", [8, 9])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_c2_keeps_accepted_history_after_rejecting_draft_rows(state_slots, start, accepted):
    kv, scores = torch.randn(start + 4, 1024, device="cuda").split(512, -1)
    state = torch.zeros(2, state_slots, 2, 512, device="cuda")
    weight = torch.rand(512, dtype=torch.bfloat16, device="cuda")
    eps = 1e-6

    def run(kv, scores, position):
        count = kv.shape[0]
        return pool_and_norm_pairs(
            kv,
            scores,
            torch.zeros(count, dtype=torch.int32, device="cuda"),
            torch.arange(position, position + count, dtype=torch.int32, device="cuda"),
            state,
            1,
            weight,
            eps,
        )

    run(kv[:start], scores[:start], 0)
    run(kv[start:], scores[start:], start)
    position = start + accepted
    new_kv, new_scores = torch.randn(2, 1024, device="cuda").split(512, -1)
    previous_kv, previous_score = kv[position - 1], scores[position - 1]
    for offset in range(2):
        actual = run(new_kv[offset : offset + 1], new_scores[offset : offset + 1], position + offset)
        if (position + offset) % 2:
            expected = previous_kv + (new_kv[offset] - previous_kv) * torch.sigmoid(new_scores[offset] - previous_score)
            torch.testing.assert_close(
                actual[0], rmsnorm_forward(expected.bfloat16()[None], weight, eps)[0], atol=0.015625, rtol=0.008
            )
        previous_kv, previous_score = new_kv[offset], new_scores[offset]


@pytest.mark.parametrize("byte_offset", [0, 2 ** 31 + 4096, 2 ** 32 + 8192])
def test_candidate_indexer_large_cache_offsets_and_graph(byte_offset):
    from lightllm.models.deepseek_v41.triton_kernel.attention import candidate_indexer_logits

    # V4.1's page table addresses 64-key slabs in 128-byte units across the
    # enclosing MLA pages. A real KV pool can put these slabs beyond 4 GiB.
    storage = torch.empty(byte_offset + 64 * 132, dtype=torch.uint8, device="cuda")
    slab = storage[byte_offset:]
    slab[: 64 * 128].view(torch.float8_e4m3fn).fill_(1)
    slab[64 * 128 :].view(torch.float32).fill_(0.5)
    cache = storage.as_strided((byte_offset // 128 + 1, 64, 1, 132), (128, 132, 132, 1))
    query = torch.ones((2, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    weights = torch.ones((2, 32), device="cuda")
    pages = torch.tensor([[byte_offset // 128], [0]], dtype=torch.int32, device="cuda")
    candidates = torch.tensor([[0], [-1]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([8, 0], dtype=torch.int32, device="cuda")

    def run():
        return candidate_indexer_logits(query, cache, weights, pages, candidates, lengths)

    expected = torch.full((2, 8), -float("inf"), device="cuda")
    expected[0].fill_(2048)
    torch.testing.assert_close(run(), expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    weights.fill_(0.25)
    expected[0].fill_(512)
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("candidate_source", [False, True])
def test_short_v41_indexer_returns_all_closed_groups(ratio, candidate_source):
    from lightllm.models.deepseek_v4.layer_infer.indexer import DeepseekV4IndexInfer

    topk = 512
    max_seq_len = topk * ratio + ratio - 1
    offsets = torch.arange(256, device="cuda", dtype=torch.int32)
    physical = (torch.tensor([3, 0, 4, 2, 1], device="cuda")[:, None] * 256 + offsets).flatten().int()
    table = torch.stack((physical, physical.view(-1, 256).flip(0).flatten()))
    req = torch.tensor([0, 1, 0, 2], dtype=torch.int32, device="cuda")
    positions = torch.tensor([0, 129 * ratio - 1, max_seq_len - 1, max_seq_len - 1], device="cuda")
    state = SimpleNamespace(
        max_kv_seq_len=max_seq_len,
        dsv4_sparse_req_idx=req,
        position_ids=positions,
        req_manager=SimpleNamespace(req_to_token_indexs=table, HOLD_REQUEST_ID=2),
    )
    indexer = DeepseekV4IndexInfer(
        1,
        dict(
            model_type="deepseek_v41",
            rms_norm_eps=1e-6,
            compress_ratios=[1, ratio],
            index_topk=topk,
            index_head_dim=128,
            index_n_heads=32,
            index_source_layer_ids=[1],
            candidate_source_layer_id=1 if candidate_source else 0,
            candidate_topk_blocks=2048,
        ),
        1,
    )
    x = torch.empty((len(req), 0), device="cuda")
    result = indexer._build_v41_metadata(x, None, state, None, False)

    counts = [1 // ratio, 129, topk, 0]
    expected = torch.full((len(req), 1, topk), -1, device="cuda", dtype=torch.int32)
    for row, count in enumerate(counts[:-1]):
        expected[row, 0, :count] = table[int(req[row]), ratio - 1 : count * ratio : ratio] // ratio
    torch.testing.assert_close(result["extra_indices"], expected, rtol=0, atol=0)
    torch.testing.assert_close(result["extra_lengths"].tolist(), counts)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("mode", ["decode", "prefill", "prefill_paged"])
@pytest.mark.parametrize("candidates", ["none", "source", "source_unused", "consumer"])
def test_paged_indexer_selection_and_graph_replay(ratio, mode, candidates, monkeypatch):
    from lightllm.models.deepseek_v4.layer_infer import indexer as indexer_module
    from lightllm.models.deepseek_v4.triton_kernel.cache_io import get_indexer_k_buffer

    keys, heads, capacity = 1031, 32, 262149
    config = DeepseekV4CacheConfig(
        (ratio,),
        head_dim=512,
        rope_head_dim=64,
        indexer_head_dim=128,
        sliding_window=128,
        short_compress_ratio=2,
        long_compress_ratio=1,
        indexer_layer_ids=(0,),
    )
    pages = (keys * ratio + 255) // 256
    storage = torch.full((pages * 256, 1, config.compressed_kv_slot_bytes[0]), 165, dtype=torch.uint8, device="cuda")
    manager = SimpleNamespace(cache_config=config, get_att_input_params=lambda layer: storage)
    cache = get_indexer_k_buffer(manager, 0)
    physical = torch.randperm(pages, device="cuda").repeat_interleave(256) * 256
    physical += torch.arange(256, device="cuda").repeat(pages)
    positions = torch.arange(keys * ratio, device="cuda")
    slots = physical[: keys * ratio].int()
    angles = torch.randn(keys * ratio + 8, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    raw = torch.randn(keys * ratio, 128, device="cuda", dtype=torch.bfloat16)
    destindex_copy_indexer_k(raw, slots, positions, cache, 256 // ratio, ratio, freqs_cis=freqs)
    closed = torch.arange(ratio - 1, keys * ratio, ratio, device="cuda")
    k = _indexer_fp8_reference(_rope_reference(raw[closed], freqs, positions[closed] - ratio + 1))
    # The indexer writer must leave every MLA byte untouched.
    main_bytes = config.get_packed_kv_bytes(256 // ratio)
    assert (storage.view(pages, -1)[:, :main_bytes] == 165).all()
    table = torch.stack((physical.int(), torch.full_like(physical.int(), -1)))
    req = torch.tensor([0, 0, 0, 1], dtype=torch.int32, device="cuda")
    query_pos = torch.tensor([0, 129 * ratio - 1, keys * ratio - 1, 0], device="cuda")
    query = torch.randn(4, heads, 128, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(4, heads, device="cuda")
    lengths = torch.tensor([keys * ratio, 1], device="cuda")
    from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo

    state = DeepseekV41InferStateInfo()
    state.__dict__.update(
        position_ids=query_pos,
        dsv4_sparse_req_idx=req,
        max_kv_seq_len=keys * ratio if candidates == "source_unused" else capacity,
        indexer_metadata=None,
        is_prefill=mode != "decode",
        max_q_seq_len=3,
        total_token_num=keys * ratio + 1,
        mem_manager=manager,
        b_req_idx=torch.tensor([0, 1], device="cuda") if mode != "decode" else req,
        b_seq_len=lengths if mode != "decode" else lengths[req.long()],
        _dsv4_token_to_batch_idx=req.long(),
        req_manager=SimpleNamespace(cache_config=config, req_to_token_indexs=table, HOLD_REQUEST_ID=1),
        candidate_block_indices=(
            None
            if candidates == "source_unused"
            else torch.tensor([[0, 2, 17, 100]] * 4, dtype=torch.int32, device="cuda")
        ),
    )
    indexer = indexer_module.DeepseekV4IndexInfer(
        0,
        dict(
            model_type="deepseek_v41",
            rms_norm_eps=1e-20,
            compress_ratios=[ratio],
            index_topk=512,
            index_head_dim=128,
            qk_rope_head_dim=64,
            index_n_heads=heads,
            index_source_layer_ids=[0],
            candidate_source_layer_id=0 if candidates in ("source", "source_unused") else 20,
            candidate_topk_blocks=2048 if candidates == "source_unused" else 4,
        ),
        1,
    )
    indexer.uses_candidate_blocks = candidates == "consumer"
    if mode == "prefill_paged":
        monkeypatch.setattr(indexer, "_use_dense_prefill", lambda _: False)
    indexer._indexer_q_weight = lambda *args, **kwargs: (lambda out: (out[0], out[1].squeeze(-1)))(
        fused_q_indexer_rope_quant(query, weights, 1.0, freqs, query_pos, apply_hadamard=False)
    )
    # Force the same chunked metadata path used by long prefill.
    from lightllm.models.deepseek_v4 import infer_struct

    monkeypatch.setattr(
        infer_struct,
        "C4_PREFILL_LOGITS_BUDGET_BYTES",
        64 * 1024 if mode == "prefill_paged" else 2 * 262400 * 4,
    )

    def run():
        result = indexer._build_v41_metadata(query, query, state, None, False)
        request_pages = mode == "prefill" or (mode == "prefill_paged" and candidates == "consumer")
        metadata = state.indexer_metadata
        assert metadata.page_table.shape[0] == (state.b_req_idx.shape[0] if request_pages else query.shape[0])
        assert (metadata.page_table_rows is not None) == request_pages
        return result

    def check(result, candidate_mask):
        q = _indexer_fp8_reference(_rope_reference(query, freqs, query_pos))
        scores = (torch.einsum("thd,kd->thk", q, k).relu() * weights[..., None]).sum(1)
        valid = (query_pos + 1) // ratio
        valid.masked_fill_(req == 1, 0)
        if candidates == "consumer":
            selected = (candidate_mask[:, :, None] == torch.arange(keys, device="cuda")[None, None, :] // 8).any(1)
            scores.masked_fill_(~selected, -float("inf"))
        inverse = torch.full((pages * 256 // ratio,), -1, device="cuda", dtype=torch.long)
        inverse[slots[closed].long() // ratio] = torch.arange(keys, device="cuda")
        for row in range(4):
            count = result["extra_lengths"][row].item()
            expected = scores[row, : valid[row]].topk(min(512, valid[row].item())).values
            expected = expected[expected.isfinite()]
            assert count == expected.numel()
            selected = result["extra_indices"][row, 0, :count].long()
            logical = inverse[selected]
            assert ((logical >= 0) & (logical < valid[row])).all()
            assert selected.unique().numel() == count
            torch.testing.assert_close(
                scores[row, logical].sort(descending=True).values, expected, atol=0.03, rtol=0.01
            )
            assert (result["extra_indices"][row, 0, count:] == -1).all()
        if candidates == "source":
            for row in range(4):
                recent = (valid[row].item() - 1) // 8
                if recent >= 0:
                    assert recent in candidate_mask[row].tolist()
                assert (candidate_mask[row] >= 0).sum().item() == min(4, (valid[row].item() + 7) // 8)
        if candidates == "source_unused":
            assert candidate_mask is None

    check(run(), state.candidate_block_indices)
    state.indexer_metadata = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    captured_mask = state.candidate_block_indices
    query.normal_()
    query_pos.copy_(torch.tensor([ratio - 1, 257 * ratio - 1, 900 * ratio - 1, 0], device="cuda"))
    if candidates == "consumer":
        captured_mask.copy_(torch.tensor([[1, 5, 30, -1]] * 4, dtype=torch.int32, device="cuda"))
    graph.replay()
    check(result, captured_mask)
    # Capture must use the real length tensors, not bake in the capture-time lengths.
    state.indexer_metadata = None
    eager = run()
    torch.testing.assert_close(
        result["extra_indices"].sort(-1).values, eager["extra_indices"].sort(-1).values, atol=0, rtol=0
    )
    torch.testing.assert_close(result["extra_lengths"], eager["extra_lengths"], atol=0, rtol=0)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("round_scale_to_power_of_two", [False, True])
def test_dense_prefill_gather_and_request_relative_logits(ratio, round_scale_to_power_of_two):
    import deep_gemm
    from lightllm.models.deepseek_v4.triton_kernel.cache_io import get_indexer_k_buffer, gather_indexer_k

    config = DeepseekV4CacheConfig(
        (ratio,),
        head_dim=512,
        rope_head_dim=64,
        indexer_head_dim=128,
        sliding_window=128,
        short_compress_ratio=2,
        long_compress_ratio=1,
        indexer_layer_ids=(0,),
    )
    storage = torch.zeros(512, 1, config.compressed_kv_slot_bytes[0], dtype=torch.uint8, device="cuda")
    manager = SimpleNamespace(cache_config=config, get_att_input_params=lambda layer: storage)
    positions = torch.cat((torch.arange(5 * ratio, device="cuda"), torch.arange(7 * ratio, device="cuda")))
    slots = torch.cat((torch.arange(5 * ratio, device="cuda") + 256, torch.arange(7 * ratio, device="cuda"))).int()
    table = torch.full((2, 256), -1, dtype=torch.int32, device="cuda")
    table[0, : 5 * ratio] = slots[: 5 * ratio]
    table[1, : 7 * ratio] = slots[5 * ratio :]
    raw = torch.randn(12 * ratio, 128, dtype=torch.bfloat16, device="cuda")
    destindex_copy_indexer_k(
        raw,
        slots,
        positions,
        get_indexer_k_buffer(manager, 0),
        256 // ratio,
        ratio,
        freqs_cis=torch.ones(7 * ratio, 32, dtype=torch.complex64, device="cuda"),
        round_scale_to_power_of_two=round_scale_to_power_of_two,
    )
    lengths = torch.tensor([5, 7], dtype=torch.int32, device="cuda")
    starts = torch.tensor([0, 5], dtype=torch.int32, device="cuda")
    keys = gather_indexer_k(
        manager, 0, torch.arange(2, dtype=torch.int32, device="cuda"), lengths, starts, table, 12, 64
    )
    expected_keys = _indexer_fp8_reference(raw[ratio - 1 :: ratio], round_scale_to_power_of_two)
    torch.testing.assert_close(keys[0].float() * keys[1][:, None], expected_keys, atol=0, rtol=0)
    query = torch.randn(4, 32, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(4, 32, device="cuda")
    first = torch.tensor([0, 0, 5, 5], dtype=torch.int32, device="cuda")
    last = torch.tensor([1, 5, 7, 12], dtype=torch.int32, device="cuda")
    logits = deep_gemm.fp8_mqa_logits(query, keys, weights, first, last, clean_logits=False, max_seqlen_k=64)
    for row, (start, end) in enumerate(zip(first.tolist(), last.tolist())):
        reference = (query[row].float() @ expected_keys[start:end].T).relu()
        reference = (reference * weights[row, :, None]).sum(0)
        torch.testing.assert_close(logits[row, : end - start], reference, atol=0.03, rtol=0.01)


def test_candidate_selection_2048_blocks_and_recent_block():
    from lightllm.models.deepseek_v41.triton_kernel.attention import select_indexer_candidates

    scores = torch.randn(6, 65536, device="cuda")
    lengths = torch.tensor([0, 7, 16384, 16385, 20000, 60000], dtype=torch.int32, device="cuda")
    indices = torch.empty(6, 2048, dtype=torch.int32, device="cuda")
    select_indexer_candidates(scores, lengths, indices)
    for row, length in enumerate(lengths.tolist()):
        blocks = (length + 7) // 8
        expected = torch.nn.functional.pad(scores[row, :length], (0, -length % 8), value=-float("inf"))
        expected = expected.view(-1, 8).amax(-1)
        if blocks:
            expected[-1] = float("inf")
        chosen = indices[row][indices[row] >= 0].long()
        assert chosen.numel() == min(2048, blocks)
        assert (chosen < blocks).all()
        torch.testing.assert_close(
            expected[chosen].sort(descending=True).values, expected.topk(min(2048, blocks)).values
        )


@pytest.mark.parametrize("ratio", [1, 2])
def test_main_cache_writer_preserves_rope_and_layer_ownership(ratio):
    page_size = 256 // ratio
    cache = torch.zeros(
        (
            2,
            2,
            DeepseekV4CacheConfig(
                (0, 0), head_dim=512, rope_head_dim=64, indexer_head_dim=128, sliding_window=128
            ).get_packed_kv_bytes(page_size),
        ),
        dtype=torch.uint8,
        device="cuda",
    )
    kv = torch.randn(3, 512, dtype=torch.bfloat16, device="cuda")
    kv[0].zero_()
    kv[:, 0] = -1e-5
    slots = torch.tensor([ratio - 1, 256 + ratio - 1, 511], dtype=torch.int32, device="cuda")
    positions = torch.tensor([0, 5, 127], dtype=torch.int32, device="cuda")
    angles = torch.randn(128, 32, device="cuda")
    freqs = torch.polar(torch.ones_like(angles), angles)
    destindex_copy_kv_dsv41(kv, freqs, slots, positions, cache[1], ratio, page_size)
    valid = (positions + 1) % ratio == 0
    rounded = _rope_reference(kv[valid], freqs, positions[valid] - ratio + 1)
    count = int(valid.sum())
    blocks = rounded[:, :448].float().reshape(count, 7, 64)
    scale = blocks.abs().amax(-1).clamp_min(1e-4) / 448
    bits = scale.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).int()
    scale = torch.exp2(exponent.float() - 127)
    fp8 = (blocks / scale[..., None]).to(torch.float8_e4m3fn).reshape(count, 448)
    expected = torch.zeros_like(cache[1])
    compressed = slots[valid].long() // ratio
    pages, offsets = compressed // page_size, compressed % page_size
    expected[pages[:, None], offsets[:, None] * 576 + torch.arange(576, device="cuda")] = torch.cat(
        (fp8.view(torch.uint8), rounded[:, 448:].contiguous().view(torch.uint8)), -1
    )
    expected[pages[:, None], page_size * 576 + offsets[:, None] * 8 + torch.arange(7, device="cuda")] = exponent.byte()
    torch.testing.assert_close(cache[1], expected, atol=0, rtol=0)
    assert cache[0].count_nonzero() == 0


def test_shifted_mhc_uses_previous_pre_and_returns_new_coefficients(monkeypatch):
    from lightllm.common.basemodel.triton_kernel.mhc import pre_norm

    monkeypatch.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", True)
    t, h = 3, 128
    x = torch.randn(t, 4 * h, dtype=torch.bfloat16, device="cuda")
    fn = torch.randn(24, 4 * h, device="cuda") * 0.01
    scale, base = torch.randn(3, device="cuda"), torch.randn(24, device="cuda")
    norm = torch.randn(h, dtype=torch.bfloat16, device="cuda")
    previous = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").expand(t, -1).contiguous()
    actual, _, _, new_pre = pre_norm.hc_pre_norm_shifted(x, previous, fn, scale, base, norm, 1e-20, 1e-20, 1e-6, 20)
    selected = x.view(t, 4, h)[:, 0].float()
    expected = (selected * torch.rsqrt(selected.square().mean(-1, keepdim=True) + 1e-20) * norm).bfloat16()
    projection = x.float() @ fn.T * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-20)
    expected_pre = torch.sigmoid(projection[:, :4] * scale[0] + base[:4]) + 1e-6
    torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.01)
    torch.testing.assert_close(new_pre, expected_pre, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("tokens", [1, 6, 16, 128])
@pytest.mark.parametrize("hidden", [128, 5120])
def test_cross_layer_mhc_preserves_shifted_coefficients_and_graph_inputs(tokens, hidden):
    from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer
    from lightllm.common.basemodel.triton_kernel.mhc import hc_post
    from lightllm.common.basemodel.triton_kernel.mhc.pre_norm import hc_pre_norm_shifted

    layer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    layer.hc_mult = 4
    layer.eps_ = layer.hc_eps = 1e-6
    layer.sinkhorn_iters = 20
    layer.engram_index = None
    layer.is_last_layer = False
    layer.defer_hc_post = True
    weight = SimpleNamespace(
        hc_attn_fn_=SimpleNamespace(weight=torch.randn(24, 4 * hidden, device="cuda") * 0.005),
        hc_attn_scale_=SimpleNamespace(weight=torch.randn(3, device="cuda")),
        hc_attn_base_=SimpleNamespace(weight=torch.randn(24, device="cuda")),
        attn_norm_=SimpleNamespace(weight=torch.randn(hidden, dtype=torch.bfloat16, device="cuda")),
    )
    residual = torch.randn(tokens, 4 * hidden, dtype=torch.bfloat16, device="cuda")
    y = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
    mix = torch.randn(tokens, 4, 4, device="cuda").softmax(-1)
    post, previous = torch.rand(tokens, 4, device="cuda"), torch.rand(tokens, 4, device="cuda")
    before = residual.clone()

    def run():
        pending = layer._hc_ffn_out(y, residual, mix, post, previous)
        assert len(pending) == 5
        return layer._hc_attn_in(pending, None, weight)

    def check(actual):
        updated = hc_post(y, residual, mix, post, 4)
        result = hc_pre_norm_shifted(
            updated,
            previous,
            weight.hc_attn_fn_.weight,
            weight.hc_attn_scale_.weight,
            weight.hc_attn_base_.weight,
            weight.attn_norm_.weight,
            1e-6,
            1e-6,
            1e-6,
            20,
        )
        expected = result[0], updated, *result[1:]
        for i, (a, b) in enumerate(zip(actual, expected)):
            torch.testing.assert_close(a, b, atol=0.04 if i < 2 else 2e-4, rtol=0.03 if i < 2 else 2e-3)
        torch.testing.assert_close(residual, before, atol=0, rtol=0)

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    previous.uniform_()
    y.normal_()
    graph.replay()
    check(captured)

    # Engram / selected DSpark boundaries and the last layer still publish completed streams.
    for last, defer in ((False, False), (True, True)):
        layer.is_last_layer, layer.defer_hc_post = last, defer
        completed, actual_pre = layer._hc_ffn_out(y, residual, mix, post, previous)
        torch.testing.assert_close(completed, hc_post(y, residual, mix, post, 4), atol=0, rtol=0)
        assert actual_pre is previous


@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("tokens", [1, 17, 256])
def test_block32_fp8_loader_and_native_gemm(scale_first, tokens):
    from lightllm.common.basemodel.layer_weights.meta_weights import ROWMMWeight
    from lightllm.common.quantization.w8a8 import FP8w8a8B32TritonQuantizationMethod
    from lightllm.common.basemodel.triton_kernel.quantization.fp8w8a8_block_gemm_kernel import (
        w8a8_block_fp8_matmul,
    )

    method = FP8w8a8B32TritonQuantizationMethod()
    method.hf_quantization_config = {"scale_fmt": "ue8m0"}
    layer = ROWMMWeight(128, [32, 32], ["gate.weight", "up.weight"], torch.bfloat16, quant_method=method)
    pack, parts = layer.mm_param, layer.mm_param_list
    raw = (torch.randn(64, 128) * 10).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-5, 0, (2, 4)).float()).to(torch.float8_e8m0fnu)
    for part, w, ws in zip(parts, raw.split(32), scale.split(1)):
        loaders = [(method.load_weight, w), (method.load_weight_scale, ws)]
        if scale_first:
            loaders.reverse()
        loaders[0][0](loaders[0][1], part)
        assert not all(part.load_ok)
        loaders[1][0](loaders[1][1], part)
        assert all(part.load_ok)
    assert pack.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(pack.weight.float().cpu(), raw.float(), atol=0, rtol=0)
    x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    x[:, :32] = 0
    blocks = x.float().unflatten(-1, (4, 32))
    sx = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 448)))
    qx = (blocks / sx[..., None]).to(torch.float8_e4m3fn).flatten(-2)
    dw = raw.float().cuda() * scale.float().cuda().repeat_interleave(32, 0).repeat_interleave(32, 1)
    dx = qx.float() * sx.repeat_interleave(32, -1)
    expected = (dx.double() @ dw.double().T).float()
    qa, _, sa, _, _ = method._dynamic_quant_input(x, pack, use_custom_tensor_mananger=False)
    torch.testing.assert_close(qa.float(), qx.float(), atol=0, rtol=0)
    torch.testing.assert_close(sa, sx, atol=0, rtol=0)
    out = torch.empty(tokens, 64, device="cuda", dtype=torch.float32)
    actual = method.apply(x, pack, out=out, use_custom_tensor_mananger=False)
    assert actual is out
    _assert_native_fp8_gemm_accuracy(actual, expected)
    # Autotune candidates with K=64/128 must still respect the checkpoint's K=32 scales.
    for tile_k in (32, 64, 128):
        w8a8_block_fp8_matmul(
            qx,
            pack.weight.T,
            sx,
            pack.weight_scale.T,
            out,
            (32, 32),
            run_config=dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=tile_k, GROUP_M=8, num_warps=4, num_stages=3),
        )
        _assert_native_fp8_gemm_accuracy(out, expected)


@pytest.mark.parametrize("m,n,k", [(1, 1792, 5120), (17, 4096, 1280), (256, 288, 5120)])
def test_block32_native_gemm_model_shapes_and_batch_invariance(m, n, k):
    from lightllm.common.basemodel.layer_weights.meta_weights import ROWMMWeight
    from lightllm.common.quantization.w8a8 import FP8w8a8B32TritonQuantizationMethod

    method = FP8w8a8B32TritonQuantizationMethod()
    method.hf_quantization_config = {"scale_fmt": "ue8m0"}
    layer = ROWMMWeight(k, [n], "proj.weight", torch.bfloat16, quant_method=method)
    method.load_weight(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02, layer.mm_param)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    qa, qw, sa, sw, _ = method._dynamic_quant_input(x, layer.mm_param, use_custom_tensor_mananger=False)
    dx = qa.float() * sa.repeat_interleave(32, -1)
    dw = qw.float() * sw.repeat_interleave(32, 0).repeat_interleave(32, 1)
    expected = (dx.double() @ dw.double()).float()
    out = torch.empty(m, n, device="cuda", dtype=torch.float32)
    layer.mm(x, out=out, use_custom_tensor_mananger=False)
    _assert_native_fp8_gemm_accuracy(out, expected)
    single = torch.empty_like(out[:1])
    layer.mm(x[:1], out=single, use_custom_tensor_mananger=False)
    torch.testing.assert_close(single, out[:1], atol=0, rtol=0)


def test_c2_first_token_has_no_compressed_history():
    from lightllm.models.deepseek_v4.layer_infer.indexer import DeepseekV4IndexInfer

    indexer = DeepseekV4IndexInfer(
        0,
        dict(
            model_type="deepseek_v41",
            rms_norm_eps=1e-20,
            compress_ratios=[2],
            index_topk=512,
            index_head_dim=128,
            qk_rope_head_dim=64,
            index_n_heads=32,
            index_source_layer_ids=[0],
            candidate_source_layer_id=20,
            candidate_topk_blocks=2048,
        ),
        1,
    )
    indexer.freqs_cis = torch.ones((1, 32), dtype=torch.complex64, device="cuda")
    config = DeepseekV4CacheConfig(
        (2,),
        head_dim=512,
        rope_head_dim=64,
        indexer_head_dim=128,
        sliding_window=128,
        short_compress_ratio=2,
        long_compress_ratio=1,
    )
    cache = torch.zeros((256, 1, config.compressed_kv_slot_bytes[0]), dtype=torch.uint8, device="cuda")
    from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo

    state = DeepseekV41InferStateInfo()
    state.__dict__.update(
        position_ids=torch.tensor([0], device="cuda"),
        dsv4_sparse_req_idx=torch.tensor([0], device="cuda"),
        max_kv_seq_len=1,
        indexer_metadata=None,
        is_prefill=False,
        b_req_idx=torch.tensor([0], dtype=torch.int32, device="cuda"),
        b_seq_len=torch.tensor([1], dtype=torch.int32, device="cuda"),
        dsv4_swa_indices=torch.full((1, 128), -1, dtype=torch.int32, device="cuda"),
        dsv4_swa_lengths=torch.ones(1, dtype=torch.int32, device="cuda"),
        mem_manager=SimpleNamespace(cache_config=config, get_att_input_params=lambda layer: cache),
        req_manager=SimpleNamespace(
            cache_config=config,
            req_to_token_indexs=torch.full((2, 256), -1, dtype=torch.int32, device="cuda"),
            HOLD_REQUEST_ID=1,
        ),
    )
    weight = SimpleNamespace(
        idx_wq_b_=SimpleNamespace(
            mm=lambda x, **kwargs: torch.zeros((x.shape[0], 4096), dtype=x.dtype, device=x.device)
        ),
        idx_weights_proj_=SimpleNamespace(mm=lambda x, out, **kwargs: out.zero_()),
    )
    x = torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda")
    metadata = indexer.build_metadata(x, x[:, :32], state, weight)
    assert metadata["extra_indices"].shape == (1, 1, 512)
    assert (metadata["extra_indices"] == -1).all()
    assert metadata["extra_lengths"].item() == 0


@pytest.mark.parametrize("intermediate_size", [128, 288])
def test_hopper_mxfp4_marlin_padding_preserves_clamped_experts(intermediate_size):
    from lightllm.common.quantization.deepgemm import MXFP4MoEQuantizationMethod
    from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.impl.marlin_impl import FuseMoeMarlin

    method = MXFP4MoEQuantizationMethod()
    w13, parts = method.create_moe_weight([intermediate_size, intermediate_size], 128, torch.bfloat16, 0, num_experts=2)
    w2, _ = method.create_moe_weight([128], intermediate_size, torch.bfloat16, 0, num_experts=2)
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    raw, decoded = [], []
    for n, k in [(intermediate_size, 128), (intermediate_size, 128), (128, intermediate_size)]:
        codes = torch.randint(0, 16, (2, n, k))
        raw.append((codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.int8))
        decoded.append((table[codes] * 0.03125).bfloat16().cuda())
    for e in range(2):
        for pack, source in [
            (parts[0].get_expert(e), raw[0][e]),
            (parts[1].get_expert(e), raw[1][e]),
            (w2.get_expert(e), raw[2][e]),
        ]:
            method.load_weight(source, pack)
            method.load_weight_scale(
                torch.full((source.shape[0], source.shape[1] // 16), 0.03125).to(torch.float8_e8m0fnu), pack
            )
    holder = SimpleNamespace(w13=w13, w2=w2, data_type_=torch.bfloat16)
    method.finalize_moe_weight(holder)
    expert = FuseMoeMarlin.__new__(FuseMoeMarlin)
    expert.quant_method = method
    expert.n_routed_experts = 2
    expert.workspace = expert.create_workspace()
    x = torch.randn(3, 128, dtype=torch.bfloat16, device="cuda") * 2
    ids = torch.tensor([[0, 1], [1, 0], [0, 1]], device="cuda")
    weights = torch.tensor([[0.4, 0.6], [0.7, 0.3], [0.2, 0.8]], device="cuda")
    actual = expert._fused_experts(x, w13, w2, weights, ids, alpha=1.0, limit=1.0, clamp_up_add_one=False)
    expected = torch.zeros_like(x, dtype=torch.float32)
    for row in range(3):
        for i in range(2):
            e = ids[row, i]
            gate = torch.nn.functional.linear(x[row], decoded[0][e]).clamp(max=1.0)
            up = torch.nn.functional.linear(x[row], decoded[1][e]).clamp(-1.0, 1.0)
            hidden = torch.nn.functional.silu(gate.float()).bfloat16() * up
            expected[row] += torch.nn.functional.linear(hidden, decoded[2][e]).float() * weights[row, i]
    torch.testing.assert_close(actual.float(), expected, atol=0.05, rtol=0.03)


@pytest.mark.parametrize("block_size", [None, 32, 128])
@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1), (4, 3)])
def test_o_projection_loads_bf16_groups_and_preserves_tp_slices(block_size, tp_size, tp_rank):
    from lightllm.common.basemodel.layer_weights.meta_weights import ROWBMMWeight, COLMMWeight
    from lightllm.models.deepseek_v41.layer_weights.transformer_layer_weight import DeepseekV41TransformerLayerWeight
    from lightllm.models.deepseek_v41.layer_infer.transformer_layer_infer import DeepseekV41TransformerLayerInfer

    groups, rank, width, hidden = 4, 128, 256, 64
    name = "layers.0.attn.wo_a.weight"
    raw = torch.randn(groups * rank, width).bfloat16() * 0.02
    weights = {name: raw}
    if block_size is not None:
        raw = (raw * 128).to(torch.float8_e4m3fn)
        scale = torch.exp2(torch.randint(-8, -3, (groups * rank // block_size, width // block_size)).float())
        weights = {name: raw, "layers.0.attn.wo_a.scale": scale.to(torch.float8_e8m0fnu)}
        reference = (raw.float() * scale.repeat_interleave(block_size, 0).repeat_interleave(block_size, 1)).bfloat16()
    else:
        reference = raw
    reference = reference.view(groups, rank, width).cuda()
    wb = torch.randn(hidden, groups * rank).bfloat16() * 0.02
    weights["layers.0.attn.wo_b.weight"] = wb
    layer = DeepseekV41TransformerLayerWeight.__new__(DeepseekV41TransformerLayerWeight)
    layer.prefix, layer.o_proj_use_mm, layer.data_type_ = "layers.0", False, torch.bfloat16
    layer.o_groups, layer.o_lora_rank, layer.n_heads, layer.head_dim = groups, rank, 8, 128
    layer.network_config_ = {"quantization_config": {"weight_block_size": [block_size, block_size]}}
    layer.experts = SimpleNamespace(quant_method=SimpleNamespace(weight_scale_suffix=None))
    layer.wo_a_ = ROWBMMWeight(groups, width, rank, name, torch.bfloat16, tp_rank=tp_rank, tp_world_size=tp_size)
    layer.wo_b_ = COLMMWeight(
        groups * rank, [hidden], "layers.0.attn.wo_b.weight", torch.bfloat16, tp_rank=tp_rank, tp_world_size=tp_size
    )
    layer.load_hf_weights(weights)
    assert layer.wo_a_.verify_load() and layer.wo_b_.verify_load()
    local_groups = groups // tp_size
    start = tp_rank * local_groups
    wa = reference[start : start + local_groups]
    torch.testing.assert_close(layer.wo_a_.weight, wa.transpose(1, 2), atol=0, rtol=0)
    wb = wb[:, start * rank : (start + local_groups) * rank].cuda()
    infer = DeepseekV41TransformerLayerInfer.__new__(DeepseekV41TransformerLayerInfer)
    infer.tp_groups, infer.qk_rope_head_dim, infer.compress_ratio = local_groups, 64, 0
    infer._tpsp_reduce = lambda input, infer_state: input
    for tokens in (1, 17):
        # FlashMLA's padded head dimension can leave a gap between token rows.
        o = torch.randn(tokens, local_groups * 2 + 1, 128, device="cuda", dtype=torch.bfloat16)[:, :-1]
        grouped = o.reshape(tokens, local_groups, width)
        projected = torch.cat([torch.nn.functional.linear(grouped[:, g], wa[g]) for g in range(local_groups)], -1)
        expected = torch.nn.functional.linear(projected, wb)
        state = SimpleNamespace(
            position_cos_sliding=torch.ones(tokens, 32, device="cuda"),
            position_sin_sliding=torch.zeros(tokens, 32, device="cuda"),
        )
        actual = infer._get_o(o, state, layer)
        torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.01)


@pytest.mark.parametrize(
    "starts,query_lengths,uses_slice,tail_token_num",
    [
        ([20, 1000, 128], [200, 3, 129], False, None),
        ([20, 1000, 128], [200, 3, 129], False, 259),
        ([20], [201], True, None),
        ([20, 1000, 128], [128, 3, 1], True, None),
    ],
    ids=["ragged-tails", "known-ragged-size", "single-tail", "whole-batch"],
)
def test_decoder_replay_rows_and_swa_floor_preserve_encoder_state(starts, query_lengths, uses_slice, tail_token_num):
    from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo

    state = DeepseekV41InferStateInfo()
    state.prefill_tail_token_num = tail_token_num
    state.req_manager = SimpleNamespace(cache_config=SimpleNamespace(sliding_window=128))
    state.prefill_att_state = SimpleNamespace(
        init_state=lambda: None,
        swa_buffer=object(),
    )
    ends = [start + length for start, length in zip(starts, query_lengths)]
    token_count = sum(query_lengths)
    state.b_q_seq_len = torch.tensor(query_lengths, dtype=torch.int32, device="cuda")
    state.b_seq_len = torch.tensor(ends, dtype=torch.int32, device="cuda")
    state.b_ready_cache_len = state.b_seq_len - state.b_q_seq_len
    state.max_q_seq_len = max(query_lengths)
    state.b1_cu_q_seq_len = torch.nn.functional.pad(state.b_q_seq_len.cumsum(0, dtype=torch.int32), (1, 0))
    state.b_q_start_loc = state.b1_cu_q_seq_len[:-1]
    state._dsv4_token_to_batch_idx = torch.repeat_interleave(
        torch.arange(len(starts), device="cuda"), state.b_q_seq_len
    )
    state.position_ids = torch.cat([torch.arange(start, end, device="cuda") for start, end in zip(starts, ends)])
    for name in (
        "input_ids",
        "mem_index",
        "dsv4_sparse_req_idx",
        "dsv4_swa_write_slots",
        "dsv4_swa_runtime_write_slots",
    ):
        setattr(state, name, torch.arange(token_count, device="cuda"))
    for name in ("position_cos_sliding", "position_sin_sliding", "position_cos_compress", "position_sin_compress"):
        setattr(state, name, torch.randn(token_count, 32, device="cuda"))
    state.dsv4_swa_indices = torch.arange(token_count * 128, dtype=torch.int32, device="cuda").view(token_count, 128)
    state.dsv4_swa_lengths = torch.full((token_count,), 128, dtype=torch.int32, device="cuda")
    all_rows = torch.arange(token_count, device="cuda")
    state.v41_sparse_selection = {"extra_indices": all_rows[:, None, None]}
    state.candidate_block_indices = all_rows[:, None]
    state.engram_hashes = all_rows[:, None, None]
    state.indexer_metadata = object()
    original_swa = state.dsv4_swa_indices.clone()
    rows = state.init_decoder_state()
    expected_q_lengths = [min(length, 128) for length in query_lengths]
    expected_ready = [end - length for end, length in zip(ends, expected_q_lengths)]
    ready_per_row = torch.tensor(expected_ready, device="cuda")[state._dsv4_token_to_batch_idx]
    expected_rows = all_rows[state.position_ids >= ready_per_row]
    assert isinstance(rows, slice) == uses_slice
    torch.testing.assert_close(all_rows[rows], expected_rows)
    decoder = state.decoder_state
    assert decoder.prefill_att_state is not state.prefill_att_state
    assert decoder.prefill_att_state.swa_buffer is state.prefill_att_state.swa_buffer
    assert decoder.req_manager is state.req_manager
    assert decoder.indexer_metadata is None
    assert state.indexer_metadata is not None
    assert decoder.max_q_seq_len == 128
    assert decoder.b_q_seq_len.tolist() == expected_q_lengths
    assert decoder.b_ready_cache_len.tolist() == expected_ready
    assert decoder.b_q_start_loc.tolist() == [sum(expected_q_lengths[:i]) for i in range(len(starts))]
    torch.testing.assert_close(decoder.engram_hashes[:, 0, 0], expected_rows)
    torch.testing.assert_close(decoder.candidate_block_indices[:, 0], expected_rows)
    torch.testing.assert_close(decoder.v41_sparse_selection["extra_indices"][:, 0, 0], expected_rows)
    expected_lengths = torch.tensor(
        [i for length in expected_q_lengths for i in range(1, length + 1)], device="cuda", dtype=torch.int32
    )
    torch.testing.assert_close(decoder.dsv4_swa_lengths, expected_lengths)
    invalid = torch.arange(128, device="cuda")[None, :] >= expected_lengths[:, None]
    assert (decoder.dsv4_swa_indices[invalid] == -1).all()
    torch.testing.assert_close(state.dsv4_swa_indices, original_swa)
    assert (state.dsv4_swa_lengths == 128).all()
    assert state.b_ready_cache_len.tolist() == starts


@pytest.mark.parametrize("in_place", [False, True])
def test_replay_shift_preserves_image_swa_sources(in_place):
    from lightllm.models.deepseek_v41.triton_kernel.attention import bound_swa_replay

    tokens, width = 512, 1152
    source_rows = tokens if in_place else 2 * tokens
    indices = torch.arange(source_rows * width, device="cuda", dtype=torch.int32).reshape(source_rows, width)
    lengths = torch.full((source_rows,), 255, device="cuda", dtype=torch.int32)
    rows = None if in_place else torch.arange(0, source_rows, 2, device="cuda")

    def full(value):
        return torch.full((tokens,), value, device="cuda", dtype=torch.int32)

    state = SimpleNamespace(
        position_ids=full(1024),
        _dsv4_token_to_batch_idx=torch.arange(tokens, device="cuda", dtype=torch.int32),
        b_ready_cache_len=full(960 if in_place else 1024),
        b_prefill_commit_start=full(1152),
        mem_index=full(17),
        dsv4_swa_indices=indices,
        dsv4_swa_lengths=lengths,
        dsv4_image_left=full(64),
        dsv4_image_right=full(127),
        req_manager=SimpleNamespace(cache_config=SimpleNamespace(sliding_window=128)),
    )
    shift = 63 if in_place else 127
    source = indices.clone()
    expected = torch.full((tokens, width), -1, device="cuda", dtype=torch.int32)
    expected[:, : 255 - shift] = (source if in_place else source[rows])[:, shift:255]
    write_slots = torch.empty_like(state.mem_index) if in_place else None
    bound_swa_replay(state, write_slots=write_slots, rows=rows)

    torch.testing.assert_close(state.dsv4_swa_indices, expected)
    torch.testing.assert_close(state.dsv4_swa_lengths, full(255 - shift))
    if in_place:
        torch.testing.assert_close(write_slots, full(-1))
    else:
        torch.testing.assert_close(indices, source)


def test_replay_masks_global_writes_and_bounds_swa_only_for_replayed_requests():
    from lightllm.models.deepseek_v41.triton_kernel.attention import bound_swa_replay

    def cuda_int(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    state = SimpleNamespace(
        position_ids=cuda_int([10, 11, 12, 20, 21, 22]),
        _dsv4_token_to_batch_idx=cuda_int([0, 0, 0, 1, 1, 1]),
        b_ready_cache_len=cuda_int([10, 20]),
        b_prefill_commit_start=cuda_int([12, 20]),
        mem_index=cuda_int([100, 101, 102, 200, 201, 202]),
        dsv4_swa_indices=torch.arange(24, dtype=torch.int32, device="cuda").view(6, 4),
        dsv4_swa_lengths=cuda_int([4] * 6),
        dsv4_image_left=None,
        dsv4_image_right=None,
        req_manager=SimpleNamespace(cache_config=SimpleNamespace(sliding_window=4)),
    )
    write_slots = torch.empty_like(state.mem_index)
    bound_swa_replay(state, write_slots=write_slots)
    torch.testing.assert_close(write_slots, cuda_int([-1, -1, 102, 200, 201, 202]))
    torch.testing.assert_close(state.mem_index, cuda_int([100, 101, 102, 200, 201, 202]))
    torch.testing.assert_close(state.dsv4_swa_lengths, cuda_int([1, 2, 3, 4, 4, 4]))
    torch.testing.assert_close(
        state.dsv4_swa_indices,
        cuda_int(
            [[0, -1, -1, -1], [4, 5, -1, -1], [8, 9, 10, -1], [12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]]
        ),
    )


@pytest.mark.parametrize(
    "expert_dtype,block_size,o_groups,vision,dspark",
    [
        ("fp4", 32, 1, False, False),
        ("fp4", 32, 2, False, False),
        ("fp8", 128, 1, False, False),
        ("fp8", 128, 2, False, False),
        ("fp8", 128, 1, True, False),
        ("fp8", 128, 1, False, True),
        ("fp8", 128, 1, True, True),
        ("fp8", 128, 64, True, True),  # Unpadded FlashMLA Q, including the DSpark path.
    ],
)
@pytest.mark.parametrize(
    "engram_layers",
    [[0], [1], [1, 3], [1, 4]],
    ids=["first-engram", "one-engram", "two-engrams", "decoder-engram"],
)
def test_text_model_constructs_and_chunked_prefill_matches_full(
    tmp_path, monkeypatch, o_groups, expert_dtype, block_size, vision, dspark, engram_layers
):
    """Exercise the real model input, paging, shared KV, attention, MoE and output paths."""
    import json
    import uuid
    from dataclasses import asdict
    from lightllm.server.core.objs.start_args_type import StartArgs
    from lightllm.utils.envs_utils import (
        set_env_start_args,
        get_env_start_args,
        get_unique_server_name,
        get_added_mtp_kv_layer_num,
    )
    from lightllm.models.deepseek_v41.model import DeepseekV41TpPartModel, DeepseekV41VisionTpPartModel
    from lightllm.models.deepseek_v41_dspark.model import DeepseekV41DSparkModel
    from lightllm.models.deepseek_v41_dspark.layer_infer.post_layer_infer import DeepseekV41DSparkPostLayerInfer
    from lightllm.models.deepseek_v41_dspark.layer_weights.pre_and_post_layer_weight import (
        DeepseekV41DSparkPreAndPostLayerWeight,
    )
    from lightllm.common.basemodel.batch_objs import ModelInput
    from lightllm.common.basemodel.layer_weights.meta_weights import MMWeightTpl, ROWBMMWeight
    from lightllm.common.basemodel.layer_weights.meta_weights.fused_moe.fused_moe_weight import FusedMoeWeight
    from lightllm.common.basemodel.layer_weights.meta_weights.base_weight import BaseWeight
    from lightllm.distributed.communication_op import dist_group_manager
    from lightllm.common.basemodel.mtp_manager import MtpManager
    from lightllm.common.basemodel.triton_kernel.mhc import pre_norm

    config = dict(
        model_type="deepseek_v41",
        expert_dtype=expert_dtype,
        architectures=["DeepseekV41ForCausalLM"],
        quantization_config=dict(
            quant_method="fp8", weight_block_size=[block_size, block_size], scale_fmt="ue8m0", expert_dtype=expert_dtype
        ),
        text_config=dict(
            vocab_size=64,
            hidden_size=128,
            num_hidden_layers=5,
            num_attention_heads=o_groups,
            num_key_value_heads=1,
            head_dim=512,
            qk_rope_head_dim=64,
            q_lora_rank=128 if block_size == 128 else 32,
            o_lora_rank=128 if block_size == 128 else 32,
            o_groups=o_groups,
            rms_norm_eps=1e-20,
            sliding_window=128,
            compress_ratios=[0, 2, 2, 1, 1],
            kv_source_layer_ids=[1, 3],
            index_source_layer_ids=[1, 3, 4],
            candidate_source_layer_id=3,
            candidate_topk_blocks=2,
            candidate_block_size=8,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=512,
            hc_mult=4,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            engram_layer_ids=engram_layers,
            engram_compressed_vocab_size=64,
            engram_pad_token_id=2,
            engram_max_ngram_size=4,
            engram_vocab_size=101,
            engram_n_heads=2,
            engram_head_dim=64,
            engram_num_embeddings=[660, 864][: len(engram_layers)],
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=6,
            moe_intermediate_size=128,
            scoring_func="sqrtsoftplus",
            norm_topk_prob=True,
            routed_scaling_factor=1.5,
            swiglu_limit=10.0,
            max_position_embeddings=512,
            rope_theta=10000.0,
            compress_rope_theta=160000.0,
        ),
    )
    if vision:
        config["vision_config"] = dict(
            num_hidden_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            intermediate_size=12,
            patch_size=2,
            rope_theta=10000,
            downsample_ratio=1,
            max_image_tokens=64,
            min_pixels=0,
            max_wh_ratio=None,
        )
    if dspark:
        config["text_config"].update(
            compress_ratios=[0, 2, 2, 1, 1, 0, 0, 0],
            num_nextn_predict_layers=3,
            dspark_block_size=5,
            dspark_noise_token_id=0,
            dspark_target_layer_ids=[2, 3, 4],
            dspark_markov_rank=128,
            dspark_n_routed_experts=4,
            dspark_num_experts_per_tok=2,
        )
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from lightllm.models.deepseek_v41.engram import EngramEmbeddingWeight

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({f"t{i}": i for i in range(64)}, unk_token="t0"))
    )
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = StartArgs(
        model_dir=str(tmp_path),
        data_type="bfloat16",
        page_size=256,
        batch_max_tokens=512,
        chunked_prefill_size=256,
        run_mode="normal",
        disable_dynamic_prompt_cache=True,
        disable_cudagraph=True,
        max_req_total_len=512,
        disable_symm_mem_allreduce=True,
        disable_flashinfer_allreduce=True,
        output_constraint_mode="none",
        mtp_mode="dspark" if dspark else None,
        mtp_step=3 if dspark else 0,
        mtp_draft_model_dir=[str(tmp_path)] if dspark else None,
    )
    set_env_start_args(asdict(args))
    get_env_start_args.cache_clear()
    get_added_mtp_kv_layer_num.cache_clear()
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_v41_" + uuid.uuid4().hex)
    get_unique_server_name.cache_clear()
    monkeypatch.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", True)
    monkeypatch.setattr(MtpManager, "_instance", None)
    torch.distributed.init_process_group("nccl", init_method=f"file://{tmp_path}/nccl", rank=0, world_size=1)
    dist_group_manager.create_groups(1)

    host_ready = []

    class TinyModel(DeepseekV41VisionTpPartModel if vision else DeepseekV41TpPartModel):
        def _autotune_warmup(self):
            assert host_ready, "Host registrations must finish before capture/autotune warmup"

        def _check_max_len_infer(self):
            pass

        def load_weights(self, weight_dict):
            # Generate a small BF16 checkpoint; use the production weight loaders below.
            weights = {}
            for layer in [self.pre_post_weight, *self.trans_layers_weight]:
                for attr in vars(layer).values():
                    if self.is_mtp_draft_model and (
                        attr is self.pre_post_weight.wte_weight_ or attr is self.pre_post_weight.lm_head_weight_
                    ):
                        continue
                    if isinstance(attr, FusedMoeWeight):
                        for expert in range(attr.n_routed_experts):
                            for name, shape in [("w1", (128, 128)), ("w3", (128, 128)), ("w2", (128, 128))]:
                                prefix = f"{attr.weight_prefix}.{expert}.{name}"
                                if expert_dtype == "fp4":
                                    weights[prefix + ".weight"] = torch.randint(
                                        -128, 128, (shape[0], shape[1] // 2), dtype=torch.int8
                                    )
                                    scale_shape = (shape[0], shape[1] // 32)
                                else:
                                    weights[prefix + ".weight"] = (torch.randn(shape) * 2).to(torch.float8_e4m3fn)
                                    scale_shape = (shape[0] // block_size, shape[1] // block_size)
                                weights[prefix + ".scale"] = torch.full(scale_shape, 0.0078125).to(torch.float8_e8m0fnu)
                    elif isinstance(attr, ROWBMMWeight):
                        name = attr.weight_names[0]
                        value = torch.randn(o_groups * attr.dim2, attr.dim1).bfloat16() * 0.02
                        weights[name] = (value / 0.0078125).to(torch.float8_e4m3fn)
                        weights[name.removesuffix("weight") + "scale"] = torch.full(
                            (value.shape[0] // block_size, value.shape[1] // block_size), 0.0078125
                        ).to(torch.float8_e8m0fnu)
                    elif isinstance(attr, MMWeightTpl):
                        for name, part in zip(attr.weight_names, attr.mm_param_list):
                            value = torch.randn(part.weight.shape).bfloat16() * 0.02
                            if attr.quant_method.method_name.startswith("fp8w8a8-"):
                                value = (value / 0.0078125).to(torch.float8_e4m3fn)
                                weights[name.removesuffix("weight") + "scale"] = torch.full(
                                    (value.shape[0] // block_size, value.shape[1] // block_size), 0.0078125
                                ).to(torch.float8_e8m0fnu)
                            weights[name] = value
                    elif isinstance(attr, EngramEmbeddingWeight):
                        weights[attr.prefix + ".weight"] = torch.randn(attr.weight.shape).to(torch.float8_e4m3fn)
                        weights[attr.prefix + ".scale"] = torch.full(attr.scale.shape, 0.03125).to(torch.float8_e8m0fnu)
                    elif isinstance(attr, BaseWeight):
                        value = (
                            torch.ones_like(attr.weight, device="cpu")
                            if "norm" in attr.weight_name
                            else torch.randn_like(attr.weight, device="cpu") * 0.02
                        )
                        weights[attr.weight_name] = value
            if self.is_mtp_draft_model:
                DeepseekV41DSparkModel.load_weights(self, weights)
            else:
                super().load_weights(weights)

    model = None
    try:
        model = TinyModel(
            dict(
                weight_dir=str(tmp_path),
                max_total_token_num=1024,
                run_mode="normal",
                max_req_num=2,
                max_seq_length=512,
                batch_max_tokens=512,
                disable_cudagraph=True,
                wait_for_host_memory=lambda: host_ready.append(True),
            )
        )
        assert host_ready == [True]
        with monkeypatch.context() as unsupported:
            unsupported.setattr(model.args, "enable_prefill_cudagraph", True)
            with pytest.raises(ValueError, match="prefill CUDA Graph"):
                model._verify_params()
        with monkeypatch.context() as fetch:
            fetch.setattr(model.args, "enable_dp_prompt_cache_fetch", True)
            model._verify_params()
        with monkeypatch.context() as cpu_cache:
            cpu_cache.setattr(model.args, "enable_cpu_cache", True)
            for role in ("normal", "prefill"):
                cpu_cache.setattr(model.args, "run_mode", role)
                for disk in (False, True):
                    cpu_cache.setattr(model.args, "enable_disk_cache", disk)
                    model._verify_params()
            cpu_cache.setattr(model.args, "run_mode", "decode")
            with pytest.raises(ValueError, match="CPU cache on Decode nodes"):
                model._verify_params()
        tokens = torch.arange(1, 301, dtype=torch.int64) % 64
        images = []
        if vision:
            from lightllm.server.router.model_infer.infer_batch import g_infer_context

            tokens[5:17] = torch.arange(1000, 1012)
            images = [dict(token_id=1000, token_num=12, start_idx=5, start_index_in_embed_cache=0)]
            embed_cache = torch.randn(12, 1, 128, device="cuda", dtype=torch.bfloat16)
            monkeypatch.setattr(
                g_infer_context, "cpu_embed_cache_client", SimpleNamespace(cpu_embed_cache_tensor=embed_cache)
            )
        model.req_manager.req_to_token_indexs[0, :512] = torch.arange(512, dtype=torch.int32, device="cuda")

        def prefill_input(start, end, req_idx=0):
            tensor = lambda value: torch.tensor([value], dtype=torch.int32)
            commit_start = start
            if model.prefill_replay_window and end - start < model.prefill_replay_window:
                start = max(0, start - model.prefill_replay_window)
            return ModelInput(
                batch_size=1,
                total_token_num=end,
                max_q_seq_len=end - start,
                max_kv_seq_len=end,
                max_cache_len=start,
                input_ids=tokens[start:end].clone(),
                b_req_idx=tensor(req_idx),
                b_mtp_index=tensor(0),
                b_seq_len=tensor(end),
                b_is_decode_req=torch.tensor([False]),
                b_ready_cache_len=tensor(start),
                b_prefill_commit_start=tensor(commit_start) if start < commit_start else None,
                b_prefill_start_loc=tensor(0),
                b_prefill_has_output_cpu=[True],
                is_prefill=True,
                multimodal_params=[{"images": images, "audios": []}],
                token_lookback=[(req_idx, start, tokens[max(0, start - model.token_lookback_depth) : start].tolist())]
                if start and model.token_lookback_depth
                else None,
            )

        def prefill(start, end, req_idx=0):
            return model.forward(prefill_input(start, end, req_idx)).logits.clone()

        def decode_input(ids, position):
            count = len(ids)
            return ModelInput(
                batch_size=count,
                total_token_num=count,
                max_q_seq_len=1,
                max_kv_seq_len=position + count,
                max_cache_len=position,
                input_ids=ids,
                b_req_idx=torch.zeros(count, dtype=torch.int32),
                b_mtp_index=torch.zeros(count, dtype=torch.int32),
                b_seq_len=torch.arange(position + 1, position + count + 1, dtype=torch.int32),
                b_position_delta=torch.zeros(count, dtype=torch.int32),
                b_shared_seq_len=torch.zeros(count, dtype=torch.int32),
                b_shared_radix_node_id=torch.zeros(count, dtype=torch.int32),
                is_prefill=False,
                multimodal_params=[{"images": [], "audios": []}] * count,
            )

        # Compare against the eager-post path, including Engram injection and CED trimming.
        with monkeypatch.context() as eager_post:
            for layer in model.layers_infer:
                eager_post.setattr(layer, "defer_hc_post", False)
            reference = model.forward(prefill_input(0, 256))
            reference_logits = reference.logits.clone()
            reference_hidden = reference.mtp_collector.spec_hidden.clone() if dspark else None
        actual = model.forward(prefill_input(0, 256))
        torch.testing.assert_close(actual.logits, reference_logits, atol=0, rtol=0)
        if dspark:
            torch.testing.assert_close(actual.mtp_collector.spec_hidden, reference_hidden, atol=0, rtol=0)
        selected = model.hidden_collector_prototype.layer_ids if dspark else ()
        for index, layer in enumerate(model.layers_infer):
            assert layer.defer_hc_post == (index + 1 not in engram_layers and index not in selected)

        # Exercise native fused decode too; the remaining checks use the Torch
        # projection to isolate attention / quantization differences.
        with monkeypatch.context() as native:
            native.setattr(pre_norm, "LIGHTLLM_DISABLE_DEEPGEMM_MHC", False)
            with monkeypatch.context() as eager_post:
                for layer in model.layers_infer:
                    eager_post.setattr(layer, "defer_hc_post", False)
                prefill(0, 256)
                reference = model.forward(decode_input(tokens[256:257], 256))
                reference_logits = reference.logits.clone()
                reference_hidden = reference.mtp_collector.spec_hidden.clone() if dspark else None
            prefill(0, 256)
            actual = model.forward(decode_input(tokens[256:257], 256))
            torch.testing.assert_close(actual.logits, reference_logits, atol=0.0625, rtol=0.03)
            if dspark:
                torch.testing.assert_close(actual.mtp_collector.spec_hidden, reference_hidden, atol=0.04, rtol=0.03)

        if dspark:
            from copy import copy
            from lightllm.models.draft_registry import DraftModelRegistry
            from lightllm.common.basemodel.cuda_graph import CudaGraph

            assert DraftModelRegistry.get_model_class(config, "dspark") is DeepseekV41DSparkModel
            assert model.req_manager.cache_config.layer_num == 8
            captured = []
            for index in (2, 3, 4):
                layer = model.layers_infer[index]
                original = layer._hc_attn_in

                def record_attention_input(hidden, state, weight, original=original):
                    streams = hidden[0] if isinstance(hidden, tuple) else hidden
                    captured.append(streams.view(-1, 4, 128).mean(1).clone())
                    return original(hidden, state, weight)

                monkeypatch.setattr(layer, "_hc_attn_in", record_attention_input)
            inp = prefill_input(0, 256)
            out = model.forward(inp)
            assert out.mtp_collector.spec_hidden.shape == (128, 384)
            assert out.mtp_collector.spec_hidden_prefill_ready_cache_len.tolist() == [128]
            assert out.mtp_collector.spec_hidden_prefill_start_loc.tolist() == [0]
            torch.testing.assert_close(out.mtp_collector.spec_hidden_prefill_input_ids, inp.input_ids[-128:])
            torch.testing.assert_close(
                out.mtp_collector.spec_hidden, torch.cat([hidden[-128:] for hidden in captured], -1), atol=0, rtol=0
            )

            class TinyDraft(DeepseekV41DSparkModel):
                load_weights = TinyModel.load_weights

                def _init_cudagraph(self):
                    self.graph = None

                def _check_max_len_infer(self):
                    pass

            draft = TinyDraft(
                dict(
                    weight_dir=str(tmp_path),
                    main_model=model,
                    mtp_previous_draft_models=[],
                    run_mode="normal",
                    max_total_token_num=1024,
                    max_req_num=2,
                    max_seq_length=512,
                    batch_max_tokens=512,
                    disable_cudagraph=True,
                )
            )
            assert draft.req_manager is model.req_manager
            assert draft.mem_manager is model.mem_manager
            assert draft.block_size == 3
            assert type(draft.post_infer) is DeepseekV41DSparkPostLayerInfer
            assert type(draft.pre_post_weight) is DeepseekV41DSparkPreAndPostLayerWeight
            assert [weight.n_routed_experts for weight in draft.trans_layers_weight] == [4, 4, 4]
            assert all(layer.num_experts_per_tok == 2 for layer in draft.layers_infer)
            assert draft.pre_post_weight.markov_w1_weight_.weight_name == "mtp.2.markov_head.embed.weight"
            # Sample the real eager KV-only entry point at target verify sizes.
            from lightllm.common.basemodel import TpPartBaseModel
            from lightllm.models.deepseek_v4_dspark.model import DeepseekV4DSparkModel

            with monkeypatch.context() as sampling:
                sampling.setattr(TpPartBaseModel, "_init_cudagraph", lambda self: None)
                sampling.setattr(draft.args, "mtp_dynamic_verify", True)
                sampling.setattr(
                    model,
                    "graph",
                    SimpleNamespace(infer_cost_ms_by_batch_size={4: 1.0, 8: 1.1}, graph_max_len_in_batch=512),
                )
                sampling.setattr(
                    draft, "_token_forward", lambda _: pytest.fail("Commit sampling must not run proposal")
                )
                DeepseekV4DSparkModel._init_cudagraph(draft)
                costs = draft.get_mtp_kv_commit_infer_costs()
                assert set(costs) == {4, 8}
                assert all(0 < value < 1000 for value in costs.values())
            assert not hasattr(draft.pre_post_weight, "hc_head_fn_")
            commit = prefill_input(128, 256)
            commit.mtp_draft_input_hiddens = out.mtp_collector.spec_hidden
            with monkeypatch.context() as kv_commit:
                kv_commit.setattr(
                    dist_group_manager,
                    "clear_deepep_buffer",
                    lambda: pytest.fail("KV-only commits must not clear the target's DeepEP buffer"),
                )
                draft.forward(commit)
            # Every draft stage owns target-hidden KV, without modifying target history.
            assert model.req_manager.req_to_swa[5:].count_nonzero() > 0

            verify = decode_input(tokens[256:260], 256)
            verified = model.forward(verify)
            verify_logits = verified.logits.clone()
            assert verified.mtp_collector.spec_hidden.shape == (4, 384)
            commit = copy(verify)
            commit.mtp_draft_input_hiddens = verified.mtp_collector.spec_hidden
            draft.forward(commit)
            history = [buffer.clone() for buffer in model.mem_manager.kv_buffer]
            proposal = decode_input(torch.tensor([int(verified.logits[-1].argmax()), 0, 0]), 260)
            eager = draft.forward(proposal)
            expected_ids = eager.mtp_collector.draft_token_ids.clone()
            expected_confidence = eager.mtp_collector.confidence_logits.clone()
            assert expected_ids.shape == (3,)
            assert expected_confidence.shape == (1, 3)
            assert torch.isfinite(expected_confidence).all()
            draft.graph = CudaGraph(3, 3, 3, max_batch_size=3, max_len_in_batch=512)
            for _ in range(2):
                actual = draft.forward(proposal)
                torch.testing.assert_close(actual.mtp_collector.draft_token_ids, expected_ids, atol=0, rtol=0)
                torch.testing.assert_close(actual.mtp_collector.confidence_logits, expected_confidence, atol=0, rtol=0)
            assert len(draft.graph.graph) == 1
            for actual, expected in zip(model.mem_manager.kv_buffer, history):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

            # Target verification must match autoregressive decode, including after rejected future rows.
            model.forward(inp)
            sequential = torch.cat(
                [model.forward(decode_input(tokens[pos : pos + 1], pos)).logits.clone() for pos in range(256, 260)]
            )
            torch.testing.assert_close(verify_logits, sequential, atol=0.0625, rtol=0.03)
            # Match the verify layout to isolate rejected-state leakage from FlashMLA batch rounding.
            model.forward(inp)
            model.forward(verify)
            clean_resume = model.forward(decode_input(tokens[257:260], 257)).logits.clone()
            model.forward(inp)
            rejected_ids = tokens[256:260].clone()
            rejected_ids[1:] = (rejected_ids[1:] + 7) % 64
            model.forward(decode_input(rejected_ids, 256))
            resumed = model.forward(decode_input(tokens[257:260], 257)).logits
            torch.testing.assert_close(resumed, clean_resume, atol=0, rtol=0)

            # CED suffix commits must preserve draft SWA across a prefix-cache hit.
            from lightllm.server.router.model_infer.mtp_speculative.proposers.dspark import DSparkProposer

            proposer = DSparkProposer(backend=SimpleNamespace(draft_models=[draft]), enable_dynmaic_mtp=False)

            def prefill_and_commit(start, end, req_idx=0):
                model_input = prefill_input(start, end, req_idx)
                output = model.forward(model_input)
                assert proposer.fill_draft_model_kv_state(model_input, output, output.logits.argmax(-1)) is None

            prefill_and_commit(0, 256)
            checkpoints = model.req_manager.create_small_page_cache_manager(1)
            model.req_manager.save_state(
                SimpleNamespace(req_idx=0, get_chuncked_input_token_len=lambda: 256), 0, checkpoints
            )
            prefill_and_commit(256, 257)
            from lightllm.models.deepseek_v4.triton_kernel.swa_cache import gather_swa_state

            positions = torch.arange(129, 257, device="cuda")
            expected = gather_swa_state(model.req_manager, 0, positions)[5:]
            model.req_manager.req_to_token_indexs[1, :256] = model.req_manager.req_to_token_indexs[0, :256]
            model.req_manager.req_to_token_indexs[1, 256] = 512
            model.req_manager.restore_state(SimpleNamespace(req_idx=1, cur_kv_len=256), checkpoints, 0)
            prefill_and_commit(256, 257, req_idx=1)
            actual = gather_swa_state(model.req_manager, 1, positions)[5:]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            return

        # Full prompt logits keep the complete decoder path; retain the exact
        # prefill/chunk/decode comparisons independently of approximate replay.
        model.return_all_prompt_logics = True
        full = prefill(0, 33)
        assert torch.isfinite(full).all()
        prefill(0, 7)
        chunked = prefill(7, 33)
        # FlashMLA's batch-dependent BF16 rounding can cross a subsequent FP8 bin boundary.
        torch.testing.assert_close(full, chunked, atol=0.0625, rtol=0.03)
        references = []
        for end in (34, 35, 36):
            references.append(prefill(0, end))

        def decode(position, req_idx=0):
            tensor = lambda value: torch.tensor([value], dtype=torch.int32)
            inp = ModelInput(
                batch_size=1,
                total_token_num=position + 1,
                max_q_seq_len=1,
                max_kv_seq_len=position + 1,
                max_cache_len=position,
                input_ids=tokens[position : position + 1].clone(),
                b_req_idx=tensor(req_idx),
                b_mtp_index=tensor(0),
                b_seq_len=tensor(position + 1),
                b_position_delta=tensor(0),
                b_shared_seq_len=tensor(0),
                b_shared_radix_node_id=tensor(0),
                is_prefill=False,
                multimodal_params=[{"images": [], "audios": []}],
                token_lookback=[
                    (req_idx, position, tokens[max(0, position - model.token_lookback_depth) : position].tolist())
                ]
                if req_idx and model.token_lookback_depth
                else None,
            )
            return model.forward(inp).logits.clone()

        # P/D restores C2 state; Engram predecessors are rebuilt from the
        # receiving request's tokens at its new physical KV pages.
        from lightllm.common.kv_cache_mem_manager.deepseek4_mem_manager import DeepseekV4AttStatePageHelper
        from lightllm.models.deepseek_v4.triton_kernel.cache_io import copy_compressed_kv_pages

        with monkeypatch.context() as pd:
            for role in ("prefill", "decode"):
                pd.setattr(model.args, "run_mode", role)
                model._verify_params()
            pd.setattr(model.args, "run_mode", "normal")
            pd.setattr(model, "return_all_prompt_logics", False)
            prefill(0, 257)
            model.req_manager.req_to_token_indexs[1, :512] = torch.arange(512, 1024, dtype=torch.int32, device="cuda")
            manager = SimpleNamespace(
                cache_config=model.req_manager.cache_config,
                req_to_token_indexs=model.req_manager.req_to_token_indexs,
                **{
                    name: getattr(model.req_manager, name)
                    for name in (
                        "req_to_swa",
                        "swa_capacity_tokens",
                        "HOLD_REQUEST_ID",
                        "HOLD_SWA_SLOT",
                        "req_to_c4_state",
                        "req_to_c4_indexer_state",
                        "req_to_c128_state",
                    )
                },
            )
            state_page = torch.empty(
                model.mem_manager.get_paged_kv_move_buffer_shape(1, 256)[-1], dtype=torch.uint8, device="cuda"
            )
            helper = DeepseekV4AttStatePageHelper(model.mem_manager)
            helper._copy_req_state(state_page, manager, 0, write=True)
            history_page = torch.empty_like(state_page).view(1, -1)
            page_id = torch.zeros(1, dtype=torch.int32, device="cuda")
            for start, end in ((0, 256), (256, 257)):
                for req, write in ((0, True), (1, False)):
                    copy_compressed_kv_pages(
                        model.mem_manager,
                        manager.req_to_token_indexs[req, start:end].long(),
                        page_id,
                        history_page,
                        to_pages=write,
                        page_size=256,
                        round_tail=True,
                    )
            expected = [decode(pos) for pos in (257, 258)]
            model.engram_hasher.history[512:769].fill_(-1)
            helper._copy_req_state(state_page, manager, 1, write=False)
            for pos, reference in zip((257, 258), expected):
                torch.testing.assert_close(decode(pos, req_idx=1), reference, atol=0, rtol=0)

        prefill(0, 33)
        eager_decode = []
        for position, expected in zip((33, 34, 35), references):
            actual = decode(position)
            torch.testing.assert_close(actual, expected, atol=0.0625, rtol=0.03)
            eager_decode.append(actual)

        from lightllm.common.basemodel.cuda_graph import CudaGraph

        model.graph = CudaGraph(1, 1, 1, max_batch_size=1, max_len_in_batch=512)
        prefill(0, 33)
        for position, expected in zip((33, 34, 35), eager_decode):
            torch.testing.assert_close(decode(position), expected, atol=0, rtol=0)
        assert len(model.graph.graph) == 1

        # Reuse a 256-token prefix in another request slot, with different suffix slots.
        model.graph = None
        model.req_manager.req_to_token_indexs[0, :512] = torch.arange(512, dtype=torch.int32, device="cuda")
        prefill(0, 256)
        checkpoints = model.req_manager.create_small_page_cache_manager(1)
        model.req_manager.save_state(
            SimpleNamespace(req_idx=0, get_chuncked_input_token_len=lambda: 256), 0, checkpoints
        )
        assert checkpoints.c4_shape[0] == 0
        assert checkpoints.indexer_shape[0] == 0
        expected_prefill = prefill(256, 257)
        expected_decode = [decode(position) for position in (257, 258)]
        model.req_manager.req_to_token_indexs[1, :256] = model.req_manager.req_to_token_indexs[0, :256]
        model.req_manager.req_to_token_indexs[1, 256:259] = torch.arange(512, 515, dtype=torch.int32, device="cuda")
        model.req_manager.restore_state(SimpleNamespace(req_idx=1, cur_kv_len=256), checkpoints, 0)
        torch.testing.assert_close(prefill(256, 257, req_idx=1), expected_prefill, atol=0, rtol=0)
        for position, expected in zip((257, 258), expected_decode):
            torch.testing.assert_close(decode(position, req_idx=1), expected, atol=0, rtol=0)

        # CPU pages must resume at new physical slots after all source Engram
        # history is lost, rather than relying on a still-resident GPU prefix.
        from lightllm.models.deepseek_v4.triton_kernel.cache_io import (
            copy_kv_buffer_to_cpu_cache,
            copy_cpu_cache_to_kv_buffer,
        )

        with monkeypatch.context() as cpu_cache:
            manager, requests = model.mem_manager, model.req_manager
            layout = manager.cache_config
            cpu_cache.setattr(model.args, "cpu_cache_token_page_size", 256)
            cpu_cache.setattr(model.args, "linear_att_hash_page_size", 256)
            cpu_cache.setattr(model.args, "linear_att_page_block_num", 1)
            torch.cuda.synchronize()
            manager.big_page_buffers.buffer[0].copy_(checkpoints.buffer[0])
            pages = torch.empty((1, layout.get_cpu_cache_big_page_bytes()), dtype=torch.uint8, pin_memory=True)
            page_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
            checkpoint_ids = torch.zeros(1, dtype=torch.int64, device="cuda")
            copy_kv_buffer_to_cpu_cache(
                manager, requests.req_to_token_indexs[0, :256].long(), page_ids, None, checkpoint_ids, pages
            )
            torch.cuda.synchronize()
            manager.big_page_buffers.buffer[0].zero_()
            model.engram_hasher.history.fill_(-99)
            requests.req_to_token_indexs[1, :512] = torch.arange(512, 1024, dtype=torch.int32, device="cuda")
            copy_cpu_cache_to_kv_buffer(
                manager, requests.req_to_token_indexs[1, :256].long(), checkpoint_ids, page_ids, pages
            )
            requests.restore_big_page_state(0, SimpleNamespace(req_idx=1, cur_kv_len=256))
            torch.testing.assert_close(prefill(256, 257, req_idx=1), expected_prefill, atol=0, rtol=0)
            for position, expected in zip((257, 258), expected_decode):
                torch.testing.assert_close(decode(position, req_idx=1), expected, atol=0, rtol=0)
            requests.req_to_token_indexs[1, :256] = requests.req_to_token_indexs[0, :256]
            requests.req_to_token_indexs[1, 256:259] = torch.arange(512, 515, dtype=torch.int32, device="cuda")
        assert len(model.mem_manager.kv_buffer) == 2
        assert (
            get_compressed_kv_buffer(model.mem_manager, 1).data_ptr()
            == get_compressed_kv_buffer(model.mem_manager, 2).data_ptr()
        )
        assert (
            get_compressed_kv_buffer(model.mem_manager, 3).data_ptr()
            == get_compressed_kv_buffer(model.mem_manager, 4).data_ptr()
        )
        model.req_manager.req_to_token_indexs[0, :512] = torch.arange(512, dtype=torch.int32, device="cuda")
        prefill(0, 256)
        full_history = [buffer.clone() for buffer in model.mem_manager.kv_buffer]
        model.return_all_prompt_logics = False
        counts = []
        decoder = model.layers_infer[max(model.config["kv_source_layer_ids"])]
        from unittest.mock import MagicMock

        write_global = MagicMock(wraps=decoder._write_global_kv)
        get_qkv = MagicMock(wraps=decoder._get_qkv)
        monkeypatch.setattr(decoder, "_write_global_kv", write_global)
        monkeypatch.setattr(decoder, "_get_qkv", get_qkv)
        original_ffn = decoder._ffn

        def record_decoder_ffn(x, state, weight):
            counts.append(x.shape[0])
            return original_ffn(x, state, weight)

        monkeypatch.setattr(decoder, "_ffn", record_decoder_ffn)
        assert torch.isfinite(prefill(0, 256)).all()
        assert counts == [128]
        assert write_global.call_count == get_qkv.call_count == 1
        assert write_global.call_args.args[0].shape[0] == 256
        assert get_qkv.call_args.args[0].shape[0] == 128
        for actual, expected in zip(model.mem_manager.kv_buffer, full_history):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        model.req_manager.save_state(
            SimpleNamespace(req_idx=0, get_chuncked_input_token_len=lambda: 256), 0, checkpoints
        )
        shared_prefix = [buffer[:256].clone() for buffer in model.mem_manager.kv_buffer]
        expected = prefill(256, 257)
        assert counts[-1] == 128
        for buffer, saved in zip(model.mem_manager.kv_buffer, shared_prefix):
            torch.testing.assert_close(buffer[:256], saved, atol=0, rtol=0)
        model.req_manager.restore_state(SimpleNamespace(req_idx=1, cur_kv_len=256), checkpoints, 0)
        # Decoder replay must not read saved SWA before the replay boundary.
        model.req_manager.req_to_swa[4, 1].fill_(255)
        torch.testing.assert_close(prefill(256, 257, req_idx=1), expected, atol=0, rtol=0)
        assert torch.isfinite(decode(257, req_idx=1)).all()
        model.req_manager.req_to_token_indexs[1, :512] = torch.arange(512, 1024, dtype=torch.int32, device="cuda")
        batch = ModelInput(
            batch_size=2,
            total_token_num=203,
            max_q_seq_len=200,
            max_kv_seq_len=200,
            max_cache_len=0,
            input_ids=torch.cat((tokens[:200], tokens[:3])),
            b_req_idx=torch.tensor([0, 1], dtype=torch.int32),
            b_mtp_index=torch.zeros(2, dtype=torch.int32),
            b_seq_len=torch.tensor([200, 3], dtype=torch.int32),
            b_is_decode_req=torch.zeros(2, dtype=torch.bool),
            b_ready_cache_len=torch.zeros(2, dtype=torch.int32),
            b_prefill_start_loc=torch.tensor([0, 200], dtype=torch.int32),
            b_prefill_has_output_cpu=[True, True],
            is_prefill=True,
            multimodal_params=[{"images": images, "audios": []}] * 2,
        )
        batched = model.forward(batch).logits.clone()
        assert counts[-1] == 131
        for request, length in ((0, 200), (1, 3)):
            reference = prefill(0, length, req_idx=request)
            torch.testing.assert_close(batched[request], reference[0], atol=0.0625, rtol=0.03)
        prefill(200, 256)
        assert counts[-1] == 128
        assert torch.isfinite(decode(256)).all()
        # Startup captures decode graphs with repeated HOLD requests before any real prefill.
        model.req_manager.free_all()
        model.mem_manager.free_all()
        model._init_padded_req()
        model.graph = CudaGraph(1, 1, 1, max_batch_size=32, max_len_in_batch=512)
        model.graph.warmup(model)
    finally:
        if model is not None:
            for allocator in (model.mem_manager.allocator,):
                allocator.shared_can_use_token_num.shm.close()
                allocator.shared_can_use_token_num.shm.unlink()
        torch.distributed.destroy_process_group()
        dist_group_manager.groups.clear()
        get_env_start_args.cache_clear()
        get_added_mtp_kv_layer_num.cache_clear()
        get_unique_server_name.cache_clear()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dim", [16, 5120])
@pytest.mark.parametrize("masked", [False, True])
def test_engram_gate_matches_reference_and_cuda_graph(dtype, dim, masked):
    from lightllm.models.deepseek_v41.engram import engram_forward

    tokens, mult = 7, 4
    # Both producers may expose row slices; no contiguous copies are needed.
    streams = torch.randn(tokens * 2, mult, dim, device="cuda", dtype=dtype)[::2]
    kv = torch.randn(tokens * 2, (mult + 1) * dim, device="cuda", dtype=dtype)[::2]
    streams[0].zero_()
    kv[0, : mult * dim].zero_()
    weight = SimpleNamespace(
        engram_embed_=SimpleNamespace(lookup=lambda _: None),
        engram_wkv_=SimpleNamespace(mm=lambda _: kv),
        engram_q_=SimpleNamespace(weight=torch.randn(mult, dim, device="cuda", dtype=dtype)),
        engram_k_=SimpleNamespace(weight=torch.randn(mult, dim, device="cuda", dtype=dtype)),
    )
    token_mask = torch.arange(tokens, device="cuda") % 2 == 0 if masked else None
    eps = 1e-20

    def reference():
        h = streams.float()
        key = kv[:, : mult * dim].float().reshape(tokens, mult, dim)
        value = kv[:, mult * dim :].float()
        dot = (h * key * weight.engram_q_.weight * weight.engram_k_.weight).sum(-1)
        dot *= torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps) * dim ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        if token_mask is not None:
            gate = torch.where(token_mask[:, None], gate, 0)
        return (h + gate[..., None] * value[:, None, :]).to(dtype)

    def check(actual):
        torch.testing.assert_close(actual, reference(), atol=0.015625 if dtype == torch.bfloat16 else 2e-6, rtol=1e-5)
        if masked:
            torch.testing.assert_close(actual[~token_mask], streams[~token_mask], atol=0, rtol=0)

    check(engram_forward(streams, None, weight, eps, token_mask))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = engram_forward(streams, None, weight, eps, token_mask)
    streams.normal_()
    kv.normal_()
    graph.replay()
    check(actual)

    expected = engram_forward(streams, None, weight, eps, token_mask)
    actual = engram_forward(streams, None, weight, eps, token_mask, out=streams)
    assert actual.data_ptr() == streams.data_ptr()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = engram_forward(streams, None, weight, eps, token_mask, out=streams)
    streams.normal_()
    kv.normal_()
    expected = engram_forward(streams, None, weight, eps, token_mask)
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_engram_image_tokens_do_not_modify_residual_streams():
    from lightllm.models.deepseek_v41.engram import engram_forward

    streams = torch.randn(3, 4, 16, device="cuda", dtype=torch.bfloat16)
    weight = SimpleNamespace(
        engram_embed_=SimpleNamespace(lookup=lambda _: torch.ones(3, 16, device="cuda")),
        engram_wkv_=SimpleNamespace(mm=lambda _: torch.ones(3, 80, device="cuda")),
        engram_q_=SimpleNamespace(weight=torch.ones(4, 16, device="cuda")),
        engram_k_=SimpleNamespace(weight=torch.ones(4, 16, device="cuda")),
    )
    token_mask = torch.tensor([True, False, True], device="cuda")
    hashes = torch.zeros(3, 1, dtype=torch.int64, device="cuda")
    expected = engram_forward(streams, hashes, weight, 1e-6)
    actual = engram_forward(streams, hashes, weight, 1e-6, token_mask=token_mask)
    torch.testing.assert_close(actual[~token_mask], streams[~token_mask], atol=0, rtol=0)
    torch.testing.assert_close(actual[token_mask], expected[token_mask], atol=0, rtol=0)
    assert not torch.equal(actual[token_mask], streams[token_mask])


def test_engram_host_embedding_uses_fp8_scales_and_zeroes_other_tp_rows(monkeypatch):
    from lightllm.models.deepseek_v41.engram import EngramEmbeddingWeight

    for key in ("GLOBAL_WORLD_SIZE", "DP_WORLD_SIZE"):
        monkeypatch.setenv("LIGHTLLM_" + key, "2")
    embedding = EngramEmbeddingWeight("layers.1.engram.embed", rows=8, dim=64)
    assert embedding._host_registration is None
    with pytest.raises(AssertionError, match="not fully loaded"):
        embedding.finalize_host_registration()
    raw = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-4, 0, (8, 2)).float()).to(torch.float8_e8m0fnu)
    embedding.load_hf_weights({embedding.prefix + ".weight": raw, embedding.prefix + ".scale": scale})
    assert embedding.verify_load()
    embedding.finalize_host_registration()
    registration = embedding._host_registration
    embedding.finalize_host_registration()
    assert embedding._host_registration is registration
    # Inspect this rank's contribution before the normal TP sum.
    embedding.tp_world_size_ = 1
    ids = torch.zeros(1, 2, 8, dtype=torch.int64, device="cuda")[:, 1, ::2]
    ids.copy_(torch.tensor([[0, 3, 4, 7]], device="cuda"))
    actual = embedding.lookup(ids).view(4, 64)
    expected = (raw.float() * scale.float().repeat_interleave(32, -1)).bfloat16().cuda()
    torch.testing.assert_close(actual[:2], expected[[0, 3]], atol=0, rtol=0)
    assert actual[2:].count_nonzero() == 0


def test_engram_prefetch_graph_reads_new_hashes_and_reduces_on_consumer_stream(monkeypatch):
    import uuid
    from lightllm.models.deepseek_v41 import engram
    from lightllm.models.deepseek_v41.infer_struct import DeepseekV41InferStateInfo

    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_v41_prefetch_" + uuid.uuid4().hex)
    embedding = engram.EngramEmbeddingWeight("layers.0.engram.embed", rows=8, dim=64)
    raw = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scale = torch.full((8, 2), 0.5).to(torch.float8_e8m0fnu)
    embedding.load_hf_weights({embedding.prefix + ".weight": raw, embedding.prefix + ".scale": scale})
    embedding.finalize_host_registration()
    state = DeepseekV41InferStateInfo()
    state.engram_stream = torch.cuda.Stream()
    state.engram_hashes = torch.zeros(2, 2, 2, dtype=torch.int64, device="cuda")
    ids = state.engram_hashes[:, 0]
    ids.copy_(torch.tensor([[0, 3], [4, 7]], device="cuda"))
    weight = SimpleNamespace(engram_embed_=embedding)
    collectives = []
    consumers = []
    embedding.tp_world_size_ = 2
    monkeypatch.setattr(engram, "all_reduce", lambda _: collectives.append(torch.cuda.current_stream().cuda_stream))

    def run():
        state.prefetch_engram(weight, 0)
        local, ready = state.engram_prefetch
        current = torch.cuda.current_stream()
        consumers.append(current.cuda_stream)
        current.wait_event(ready)
        local.record_stream(current)
        return embedding.lookup(ids, local_embedding=local)

    expected = (raw.float() * 0.5).bfloat16().cuda()
    torch.testing.assert_close(run(), expected[ids].flatten(1), atol=0, rtol=0)
    assert collectives == [torch.cuda.current_stream().cuda_stream]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    assert collectives == consumers
    assert state.engram_stream.cuda_stream not in collectives
    ids.copy_(torch.tensor([[7, 4], [3, 0]], device="cuda"))
    graph.replay()
    torch.testing.assert_close(actual, expected[ids].flatten(1), atol=0, rtol=0)


def test_engram_dp_ranks_share_host_table_and_load_once(monkeypatch):
    import uuid
    from lightllm.models.deepseek_v41.engram import EngramEmbeddingWeight
    from lightllm.utils.envs_utils import get_unique_server_name

    monkeypatch.setenv("LIGHTLLM_DP_SIZE", "2")
    monkeypatch.setenv("LIGHTLLM_UNIQUE_SERVICE_NAME_ID", "test_v41_engram_" + uuid.uuid4().hex)
    get_unique_server_name.cache_clear()
    first = EngramEmbeddingWeight("layers.1.engram.embed", rows=8, dim=64)
    second = EngramEmbeddingWeight("layers.1.engram.embed", rows=8, dim=64)
    try:
        raw = torch.randn(8, 64).to(torch.float8_e4m3fn)
        scales = torch.full((8, 2), 0.125).to(torch.float8_e8m0fnu)
        first.load_hf_weights({first.prefix + ".weight": raw, first.prefix + ".scale": scales})
        assert first._host_shm.name == second._host_shm.name
        assert second.verify_load()
        assert first._host_registration is None and second._host_registration is None
        first.finalize_host_registration()
        second.finalize_host_registration()
        # A later rank must neither zero nor reload a table already used by another rank.
        second.load_hf_weights({second.prefix + ".weight": torch.zeros_like(raw)})
        indices = torch.tensor([[0, 3, 7]], dtype=torch.int64, device="cuda")
        expected = (raw.float()[[0, 3, 7]] * 0.125).bfloat16().cuda().view(1, -1)
        torch.testing.assert_close(first.lookup(indices), expected, atol=0, rtol=0)
        torch.testing.assert_close(second.lookup(indices), expected, atol=0, rtol=0)
    finally:
        torch.cuda.synchronize()
        first._host_registration.close()
        second._host_registration.close()
        first._host_shm.unlink()
        get_unique_server_name.cache_clear()


@pytest.mark.parametrize("tokens", [0, 1, 6, 17, 513])
@pytest.mark.parametrize("heads", [2, 8])
@pytest.mark.parametrize("vision", [False, True])
def test_engram_fused_hash_matches_torch_for_ragged_inputs_and_graph(monkeypatch, tokens, heads, vision):
    from lightllm.models.deepseek_v41 import engram

    config = dict(
        vision_n_layers=int(vision),
        engram_compressed_vocab_size=64,
        engram_pad_token_id=2,
        engram_max_ngram_size=4,
        engram_layer_ids=[1, 14],
        engram_vocab_size=101,
        engram_n_heads=heads,
    )
    monkeypatch.setattr(engram, "build_compressed_token_map", lambda _: (list(range(64)), 64))
    length = tokens + 132
    table = torch.randperm(3 * length, device="cuda").int().view(3, length)
    hasher = engram.EngramHasher(config, None, table.numel())
    hasher.history.random_(64)
    hasher.history[table[:, 126].long()] = -1 if vision else 0
    row = torch.arange(tokens, device="cuda")
    req = (row % 3).int()
    position = (row // 3 + torch.tensor([0, 127, 130], device="cuda")[req.long()]).int()
    ids = torch.randint(64, (tokens,), device="cuda")
    if vision:
        ids[::5] = 1000
    state = SimpleNamespace(
        input_ids=ids,
        position_ids=position,
        dsv4_sparse_req_idx=req,
        mem_index=table[req.long(), position.long()],
        req_manager=SimpleNamespace(req_to_token_indexs=table),
    )
    before = hasher.history.clone()

    def reference():
        hasher.history[state.mem_index.long()] = hasher._map_token_ids(ids)
        positions, reqs = position.long(), req.long()
        blocked = torch.zeros_like(positions, dtype=torch.bool)
        previous_tokens = []
        for shift in range(hasher.order):
            slot = table[reqs, (positions - shift).clamp_min(0)].long()
            source = hasher.history[slot]
            blocked |= (positions < shift) | (source == -1)
            previous_tokens.append(torch.where(blocked, hasher.pad, source))
        products = torch.stack(previous_tokens, -1)[:, None, :] * hasher.multipliers[None, :, :]
        rolling, hashes = products[..., 0], []
        for shift in range(1, hasher.order):
            rolling = torch.bitwise_xor(rolling, products[..., shift])
            hashes.append(rolling[..., None] % hasher.primes[:, (shift - 1) * heads : shift * heads])
        return torch.cat(hashes, -1) + hasher.offsets

    expected = reference()
    expected_history = hasher.history.clone()
    hasher.history.copy_(before)
    torch.testing.assert_close(hasher(state), expected, atol=0, rtol=0)
    torch.testing.assert_close(hasher.history, expected_history, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = hasher(state)
    ids.random_(64)
    hasher.history.copy_(before)
    expected = reference()
    expected_history = hasher.history.clone()
    hasher.history.copy_(before)
    graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(hasher.history, expected_history, atol=0, rtol=0)


@pytest.mark.parametrize("vision", [False, True])
def test_engram_hashes_survive_chunk_and_swa_page_boundaries(monkeypatch, vision):
    from lightllm.models.deepseek_v41 import engram
    import numpy as np

    config = dict(
        vision_n_layers=int(vision),
        engram_compressed_vocab_size=64,
        engram_pad_token_id=2,
        engram_max_ngram_size=4,
        engram_layer_ids=[1, 14],
        engram_vocab_size=101,
        engram_n_heads=2,
    )
    monkeypatch.setattr(engram, "build_compressed_token_map", lambda _: (list(range(64)), 64))
    hasher = engram.EngramHasher(config, None, 512)
    ids = torch.arange(135, dtype=torch.int64, device="cuda") % 64
    if vision:
        ids[127:130] = torch.arange(1000, 1003, device="cuda")
    # Physical pages deliberately differ from logical sequence pages.
    pages = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32, device="cuda")
    table = (pages[:, :, None] * 128 + torch.arange(128, device="cuda")).flatten(1)

    def state(start, end, req_idx=0):
        positions = torch.arange(start, end, dtype=torch.int32, device="cuda")
        return SimpleNamespace(
            position_ids=positions,
            input_ids=ids[start:end],
            dsv4_sparse_req_idx=torch.full_like(positions, req_idx),
            mem_index=table[req_idx, positions.long()],
            req_manager=SimpleNamespace(req_to_token_indexs=table),
        )

    full = hasher(state(0, 135))
    chunked = torch.cat([hasher(state(0, 127)), hasher(state(127, 129)), hasher(state(129, 135))])
    torch.testing.assert_close(full, chunked, atol=0, rtol=0)
    # Independent scalar n-gram reference at the sequence start and page transition.
    for pos in (0, 1, 127, 128, 130, 131, 134):
        for layer, lid in enumerate(config["engram_layer_ids"]):
            bound = (np.iinfo(np.int64).max // 64) // 2
            multipliers = np.random.default_rng(10007 * lid).integers(0, bound, size=4, dtype=np.int64) * 2 + 1
            rolling = 0
            blocked = False
            for shift in range(4):
                blocked |= pos < shift or int(ids[pos - shift]) >= 64
                token = 2 if blocked else int(ids[pos - shift])
                rolling ^= token * int(multipliers[shift])
                if shift:
                    for head in range(2):
                        col = (shift - 1) * 2 + head
                        expected = rolling % int(hasher.primes[layer, col]) + int(hasher.offsets[layer, col])
                        assert int(full[pos, layer, col]) == expected

    # Simulate GPU/CPU cache restoration or P/D transfer into unrelated physical slots.
    manager = SimpleNamespace(req_to_token_indexs=table)
    for start in (1, 2, 3, 127, 129, 130):
        hasher.history.fill_(-99)
        tail = ids[max(0, start - 3) : start].tolist()
        hasher.restore_history([(1, start, tail)], manager)
        restored = hasher(state(start, 135, req_idx=1))
        torch.testing.assert_close(restored, full[start:], atol=0, rtol=0)

    graph = torch.cuda.CUDAGraph()
    replay_state = state(130, 135, req_idx=1)
    with torch.cuda.graph(graph):
        replayed = hasher(replay_state)
    hasher.history.fill_(-99)
    hasher.restore_history([(1, 130, ids[127:130].tolist())], manager)
    graph.replay()
    torch.testing.assert_close(replayed, full[130:], atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [2049, 6145])
def test_engram_bounded_prefill_matches_serial_and_reuses_two_buffers(monkeypatch, tokens):
    from lightllm.models.deepseek_v41.engram import (
        EngramEmbeddingWeight,
        engram_forward,
    )

    embedding = EngramEmbeddingWeight("layers.1.engram.embed", rows=64, dim=64)
    embedding.load_hf_weights(
        {
            embedding.prefix + ".weight": torch.randn(64, 64).to(torch.float8_e4m3fn),
            embedding.prefix + ".scale": torch.ones(64, 2).to(torch.float8_e8m0fnu),
        }
    )
    embedding.finalize_host_registration()
    dim, heads = 128, 24
    projection = torch.randn(heads * 64, 5 * dim, device="cuda", dtype=torch.bfloat16) * 0.01
    weight = SimpleNamespace(
        engram_embed_=embedding,
        engram_wkv_=SimpleNamespace(mm=lambda x: x @ projection),
        engram_q_=SimpleNamespace(weight=torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)),
        engram_k_=SimpleNamespace(weight=torch.randn(4, dim, device="cuda", dtype=torch.bfloat16)),
    )
    streams = torch.randn(tokens, 4, dim, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(64, (tokens, heads), device="cuda")
    mask = torch.arange(tokens, device="cuda") % 5 != 0
    expected = engram_forward(streams, indices, weight, 1e-6, mask)
    allocations = []
    gather = embedding.gather_local

    def record_gather(ids, out=None):
        assert out is not None and out.shape[0] <= 2048
        allocations.append(out.untyped_storage().data_ptr())
        return gather(ids, out=out)

    monkeypatch.setattr(embedding, "gather_local", record_gather)
    original = streams.clone()
    result = engram_forward(
        streams,
        indices,
        weight,
        1e-6,
        mask,
        out=streams,
        prefetch_stream=torch.cuda.Stream(),
    )
    torch.testing.assert_close(result, expected, atol=0.015625, rtol=0.01)
    torch.testing.assert_close(result[~mask], original[~mask], atol=0, rtol=0)
    assert len(set(allocations)) == 2


@pytest.mark.parametrize("row_repeats", [1, 8])
def test_candidate_indexer_fixed_capacity_short_rows_and_updated_graph(row_repeats):
    from lightllm.models.deepseek_v41.triton_kernel.attention import (
        candidate_indexer_logits,
    )

    rows, context, width = 4 * row_repeats, 8192, 2048
    storage = torch.empty((context // 64, 64 * 132), dtype=torch.uint8, device="cuda")
    storage[:, : 64 * 128].view(torch.float8_e4m3fn).fill_(1)
    storage[:, 64 * 128 :].view(torch.float32).fill_(0.5)
    cache = storage.view(-1, 64, 1, 132)
    pages = torch.randperm(context // 64, dtype=torch.int32, device="cuda").expand(rows, -1).contiguous()
    query = torch.ones(rows, 32, 128, dtype=torch.float8_e4m3fn, device="cuda")
    weights = torch.ones(rows, 32, device="cuda")
    lengths = torch.tensor([0, 1024, 1081, 8192], dtype=torch.int32, device="cuda").repeat(row_repeats)
    candidates = torch.full((rows, width), -1, dtype=torch.int32, device="cuda")
    candidates[:, : context // 8] = torch.arange(context // 8, device="cuda")

    def check(actual):
        positions = (candidates[:, :, None] * 8 + torch.arange(8, device="cuda")).flatten(1)
        valid = (candidates[:, :, None] >= 0).expand(-1, -1, 8).flatten(1) & (positions < lengths[:, None])
        expected = torch.where(valid, 2048.0, -float("inf"))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    check(candidate_indexer_logits(query, cache, weights, pages, candidates, lengths))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = candidate_indexer_logits(query, cache, weights, pages, candidates, lengths)
    lengths.copy_(torch.tensor([8192, 0, 1, 1024], device="cuda", dtype=torch.int32).repeat(row_repeats))
    graph.replay()
    check(actual)
