from types import SimpleNamespace

import pytest
import torch

from lightllm.common.rope import MRope, MultiAxisRope, Rope, RopeConfig, get_rope
from lightllm.common.rope.scaling import DefaultRopeConfig

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="RoPE kernels need CUDA")

TOLERANCE = {torch.float32: 1e-5, torch.bfloat16: 2e-2, torch.float16: 2e-3}


def _rope(head_dim, rotary_dim, dtype, max_position=4096, base=10000.0, **fields):
    cfg = DefaultRopeConfig(head_dim=head_dim, rotary_dim=rotary_dim, base=base, max_position=max_position, **fields)
    rope_cls = MRope if cfg.mrope_section else Rope
    return rope_cls(cfg, dtype=dtype)


def _rotate_reference(x, cos, sin, rotary_dim, is_neox_style):
    """Rotates ``x`` [T, H, D] by per-token angles ``cos``/``sin`` [T, rotary_dim // 2] in float32."""
    out = x.float().clone()
    half = rotary_dim // 2
    cos, sin = cos.float()[:, None, :], sin.float()[:, None, :]
    if is_neox_style:
        x0, x1 = out[..., :half].clone(), out[..., half:rotary_dim].clone()
        out[..., :half], out[..., half:rotary_dim] = x0 * cos - x1 * sin, x0 * sin + x1 * cos
    else:
        x0, x1 = out[..., 0:rotary_dim:2].clone(), out[..., 1:rotary_dim:2].clone()
        out[..., 0:rotary_dim:2], out[..., 1:rotary_dim:2] = x0 * cos - x1 * sin, x0 * sin + x1 * cos
    return out.to(x.dtype)


def _assert_rotated(actual, expected, rotary_dim, dtype):
    tolerance = TOLERANCE[dtype]
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    # Channels past rotary_dim pass through untouched.
    assert torch.equal(actual[..., rotary_dim:], expected[..., rotary_dim:])


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "head_dim,rotary_dim,q_heads,k_heads,is_neox_style",
    [
        (128, 128, 8, 2, True),  # Llama / Qwen
        (128, 32, 8, 2, True),  # partial rotary
        (80, 20, 6, 6, True),  # half rotary dim 10 is not a power of two
        (160, 40, 8, 4, True),  # half rotary dim 20 is not a power of two
        (96, 96, 12, 4, True),  # Phi3: half rotary dim 48
        (64, 64, 16, 1, False),  # DeepSeek2 rope part, GPT-J layout
        (64, 64, 128, 1, False),
        (256, 64, 4, 1, False),  # GPT-J layout with partial rotary
        (80, 20, 6, 6, False),  # GPT-J layout, half rotary dim not a power of two
        (256, 128, 4, 1, True),  # Gemma4 proportional / partial global layers
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 17, 300, 3000])
def test_rope_matches_reference(dtype, head_dim, rotary_dim, q_heads, k_heads, is_neox_style, num_tokens):
    torch.manual_seed(0)
    rope = _rope(head_dim=head_dim, rotary_dim=rotary_dim, dtype=dtype, is_neox_style=is_neox_style)
    # q and k are strided views of fused projections, as in the layers.
    qkv = torch.randn(num_tokens, (q_heads + 2 * k_heads) * head_dim, dtype=dtype, device="cuda")
    q = qkv[:, : q_heads * head_dim].view(num_tokens, q_heads, head_dim)
    k = qkv[:, q_heads * head_dim :].view(num_tokens, 2 * k_heads, head_dim)[:, :k_heads, :]
    v_before = qkv[:, q_heads * head_dim :].view(num_tokens, 2 * k_heads, head_dim)[:, k_heads:, :].clone()
    positions = torch.randint(0, rope.config.max_position, (num_tokens,), device="cuda")
    cos, sin = rope.cos_cached[positions], rope.sin_cached[positions]
    expected_q = _rotate_reference(q, cos, sin, rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    expected_k = _rotate_reference(k, cos, sin, rotary_dim=rotary_dim, is_neox_style=is_neox_style)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, rotary_dim=rotary_dim, dtype=dtype)
    _assert_rotated(k, expected_k, rotary_dim=rotary_dim, dtype=dtype)
    assert torch.equal(qkv[:, q_heads * head_dim :].view(num_tokens, 2 * k_heads, head_dim)[:, k_heads:, :], v_before)


@requires_cuda
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_rope_without_k(position_dtype):
    torch.manual_seed(0)
    rope = _rope(head_dim=64, rotary_dim=64, dtype=torch.bfloat16, is_neox_style=True)
    q = torch.randn(9, 4, 64, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(100, 109, device="cuda", dtype=position_dtype)
    cos, sin = rope.cos_cached[positions.long()], rope.sin_cached[positions.long()]
    expected = _rotate_reference(q, cos, sin, rotary_dim=64, is_neox_style=True)

    rope(positions, q)

    _assert_rotated(q, expected, rotary_dim=64, dtype=torch.bfloat16)


@requires_cuda
def test_rope_with_no_tokens_is_a_no_op():
    rope = _rope(head_dim=128, rotary_dim=128, dtype=torch.bfloat16)
    q = torch.empty(0, 4, 128, dtype=torch.bfloat16, device="cuda")
    rope(torch.empty(0, dtype=torch.int64, device="cuda"), q, q.clone())


def _mrope_angles(rope, positions):
    """Per-token angles of MRoPE: frequency ``i`` takes the row of its temporal / height / width position."""
    section = rope.config.mrope_section
    half = rope.config.rotary_dim // 2
    axis = torch.zeros(half, dtype=torch.long)
    for i in range(half):
        if rope.config.mrope_interleaved:
            if i % 3 == 1 and i < 3 * section[1]:
                axis[i] = 1
            elif i % 3 == 2 and i < 3 * section[2]:
                axis[i] = 2
        else:
            axis[i] = 0 if i < section[0] else (1 if i < section[0] + section[1] else 2)
    rows = positions[axis.cuda()].T  # [T, half]
    channels = torch.arange(half, device="cuda")
    return rope.cos_cached[rows, channels], rope.sin_cached[rows, channels]


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "head_dim,rotary_dim,section,interleaved,q_heads,k_heads",
    [
        (128, 128, (16, 24, 24), False, 28, 4),  # Qwen2-VL
        (128, 128, (24, 20, 20), True, 32, 8),  # Qwen3-VL
        (256, 64, (11, 11, 10), True, 24, 4),  # Qwen3.5: partial rotary
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 300])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_mrope_matches_reference(
    dtype, head_dim, rotary_dim, section, interleaved, q_heads, k_heads, num_tokens, is_neox_style
):
    torch.manual_seed(0)
    rope = _rope(
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        dtype=dtype,
        mrope_section=section,
        mrope_interleaved=interleaved,
        is_neox_style=is_neox_style,
    )
    q = torch.randn(num_tokens, q_heads * head_dim, dtype=dtype, device="cuda").view(num_tokens, q_heads, head_dim)
    cache_kv = torch.randn(num_tokens, 2 * k_heads, head_dim, dtype=dtype, device="cuda")
    k = cache_kv[:, :k_heads, :]
    positions = torch.randint(0, rope.config.max_position, (3, num_tokens), device="cuda")
    cos, sin = _mrope_angles(rope, positions)
    expected_q = _rotate_reference(q, cos, sin, rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    expected_k = _rotate_reference(k, cos, sin, rotary_dim=rotary_dim, is_neox_style=is_neox_style)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, rotary_dim=rotary_dim, dtype=dtype)
    _assert_rotated(k, expected_k, rotary_dim=rotary_dim, dtype=dtype)


@requires_cuda
def test_mrope_with_equal_axes_is_plain_rope():
    torch.manual_seed(0)
    config = DefaultRopeConfig(
        head_dim=128,
        rotary_dim=128,
        base=10000.0,
        max_position=4096,
        mrope_section=(24, 20, 20),
        mrope_interleaved=True,
    )
    mrope = get_rope(config, dtype=torch.float32, rope_cls=MRope)
    rope = get_rope(config, dtype=torch.float32)
    assert rope.cos_cached is mrope.cos_cached and rope.sin_cached is mrope.sin_cached
    q = torch.randn(33, 8, 128, dtype=torch.float32, device="cuda")
    k = torch.randn(33, 2, 128, dtype=torch.float32, device="cuda")
    q_ref, k_ref = q.clone(), k.clone()
    positions = torch.randint(0, 4096, (33,), device="cuda")

    mrope(positions.unsqueeze(0).expand(3, -1), q, k)
    rope(positions, q_ref, k_ref)

    torch.testing.assert_close(q, q_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(k, k_ref, rtol=1e-6, atol=1e-6)


@requires_cuda
def test_multi_axis_rope_rotates_each_section_with_its_axis():
    # Neo: temporal RoPE over the first half of each head, two spatial axes over a quarter each.
    torch.manual_seed(0)
    dtype = torch.bfloat16
    temporal = _rope(head_dim=64, rotary_dim=64, dtype=dtype, base=1000000.0)
    spatial = _rope(head_dim=32, rotary_dim=32, dtype=dtype)
    rope = MultiAxisRope([temporal, spatial, spatial])
    assert rope.head_dim == 128
    q = torch.randn(21, 8, 128, dtype=dtype, device="cuda")
    k = torch.randn(21, 2, 128, dtype=dtype, device="cuda")
    positions = torch.randint(0, 4096, (3, 21), device="cuda")
    expected_q, expected_k = q.clone(), k.clone()
    for axis, (start, end, part) in enumerate([(0, 64, temporal), (64, 96, spatial), (96, 128, spatial)]):
        cos, sin = part.cos_cached[positions[axis]], part.sin_cached[positions[axis]]
        dim = end - start
        expected_q[..., start:end] = _rotate_reference(q[..., start:end], cos, sin, rotary_dim=dim, is_neox_style=True)
        expected_k[..., start:end] = _rotate_reference(k[..., start:end], cos, sin, rotary_dim=dim, is_neox_style=True)

    rope(positions, q, k)

    torch.testing.assert_close(q, expected_q, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k, expected_k, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("head_dim,rotary_dim", [(80, 20), (160, 40), (96, 96), (128, 64)])
def test_rope_strided_views_preserve_unwritten_lanes(dtype, is_neox_style, head_dim, rotary_dim):
    torch.manual_seed(42)
    tokens, q_heads, k_heads = 17, 5, 3
    rope = _rope(head_dim=head_dim, rotary_dim=rotary_dim, dtype=dtype, is_neox_style=is_neox_style)
    q_storage = torch.randn(tokens + 2, q_heads + 1, head_dim * 2, device="cuda", dtype=dtype)
    q = q_storage[1:-1, :q_heads, ::2]
    q_before = q_storage.clone()
    k_storage = torch.randn(tokens + 2, 2 * k_heads + 1, head_dim * 2, device="cuda", dtype=dtype)
    k = k_storage[1:-1, :k_heads, ::2]
    k_before = k_storage.clone()
    positions = torch.randint(0, rope.config.max_position, (tokens,), device="cuda")
    cos, sin = rope.cos_cached[positions], rope.sin_cached[positions]
    expected_q = _rotate_reference(q, cos, sin, rotary_dim=rotary_dim, is_neox_style=is_neox_style)
    expected_k = _rotate_reference(k, cos, sin, rotary_dim=rotary_dim, is_neox_style=is_neox_style)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, rotary_dim=rotary_dim, dtype=dtype)
    _assert_rotated(k, expected_k, rotary_dim=rotary_dim, dtype=dtype)
    for storage, before, heads in ((q_storage, q_before, q_heads), (k_storage, k_before, k_heads)):
        written = torch.zeros_like(storage, dtype=torch.bool)
        written[1:-1, :heads, : rotary_dim * 2 : 2] = True
        assert torch.equal(storage[~written], before[~written])


@requires_cuda
def test_rope_reuses_tables_on_requested_cuda_device():
    current = torch.device("cuda", torch.cuda.current_device())
    config = RopeConfig.from_hf_config({"rope_theta": 10000.0}, head_dim=64, max_position=32)
    Rope.clear_cache()
    try:
        for device in ("cuda", current):
            first = get_rope(config, dtype=torch.bfloat16, device=device)
            second = get_rope(config, dtype=torch.bfloat16, device=device)
            assert first.cos_cached.device == current
            assert first.cos_cached is second.cos_cached
            assert first.sin_cached is second.sin_cached
    finally:
        Rope.clear_cache()


@requires_cuda
def test_longrope_mixed_short_and_long_prefill_matches_reference_on_cuda():
    from lightllm.models.phi3.infer_struct import Phi3InferStateInfo

    torch.manual_seed(0)
    original = 64
    config = {
        "rope_theta": 10000.0,
        "max_seq_length": 128,
        "max_position_embeddings": 128,
        "original_max_position_embeddings": original,
        "rope_scaling": {
            "type": "longrope",
            "short_factor": [1.0 + 0.05 * i for i in range(32)],
            "long_factor": [2.0 + 0.1 * i for i in range(32)],
        },
    }
    rope_config = RopeConfig.from_hf_config(config, head_dim=64, max_position=config["max_seq_length"])
    rope = get_rope(rope_config, dtype=torch.float32)
    state = Phi3InferStateInfo()
    state.is_prefill = True
    state.input_ids = torch.empty(128, dtype=torch.int64, device="cuda")
    state.b_seq_len = torch.tensor([32, 96], dtype=torch.int32, device="cuda")
    state.b_ready_cache_len = torch.zeros_like(state.b_seq_len)
    state.init_some_extra_state(SimpleNamespace(longrope_threshold=original))

    q = torch.randn(32 + 96, 4, 64, device="cuda", dtype=torch.float32)
    k = torch.randn(32 + 96, 2, 64, device="cuda", dtype=torch.float32)
    short_rows = torch.arange(32, device="cuda")
    long_rows = original + torch.arange(96, device="cuda")
    expected_rows = torch.cat([short_rows, long_rows])
    expected_q = _rotate_reference(
        q, rope.cos_cached[expected_rows], rope.sin_cached[expected_rows], rotary_dim=64, is_neox_style=True
    )
    expected_k = _rotate_reference(
        k, rope.cos_cached[expected_rows], rope.sin_cached[expected_rows], rotary_dim=64, is_neox_style=True
    )

    rope(state.position_ids, q, k)

    _assert_rotated(q, expected_q, rotary_dim=64, dtype=torch.float32)
    _assert_rotated(k, expected_k, rotary_dim=64, dtype=torch.float32)
