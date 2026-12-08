import subprocess
import sys

import pytest
import torch

from lightllm.common.rope import (
    ROPE_BACKENDS,
    MRope,
    MultiAxisRope,
    Rope,
    RopeBackend,
    RopeSpec,
    get_backend,
    register_backend,
    registered_backends,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="RoPE kernels need CUDA")

TOLERANCE = {torch.float32: 1e-5, torch.bfloat16: 2e-2, torch.float16: 2e-3}


def _rope(head_dim, rotary_dim, dtype, max_position=4096, base=10000.0, **fields):
    spec = RopeSpec(head_dim=head_dim, rotary_dim=rotary_dim, base=base, max_position=max_position, **fields)
    return (MRope if spec.mrope_section else Rope).build(spec, dtype=dtype)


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
        (80, 20, 6, 6, True),  # StableLM: half rotary dim 10 is not a power of two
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
    rope = _rope(head_dim, rotary_dim, dtype, is_neox_style=is_neox_style)
    # q and k are strided views of fused projections, as in the layers.
    qkv = torch.randn(num_tokens, (q_heads + 2 * k_heads) * head_dim, dtype=dtype, device="cuda")
    q = qkv[:, : q_heads * head_dim].view(num_tokens, q_heads, head_dim)
    k = qkv[:, q_heads * head_dim :].view(num_tokens, 2 * k_heads, head_dim)[:, :k_heads, :]
    v_before = qkv[:, q_heads * head_dim :].view(num_tokens, 2 * k_heads, head_dim)[:, k_heads:, :].clone()
    positions = torch.randint(0, rope.spec.max_position, (num_tokens,), device="cuda")
    cos, sin = rope.cos_cached[positions], rope.sin_cached[positions]
    expected_q = _rotate_reference(q, cos, sin, rotary_dim, is_neox_style)
    expected_k = _rotate_reference(k, cos, sin, rotary_dim, is_neox_style)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, rotary_dim, dtype)
    _assert_rotated(k, expected_k, rotary_dim, dtype)
    assert torch.equal(qkv[:, q_heads * head_dim :].view(num_tokens, 2 * k_heads, head_dim)[:, k_heads:, :], v_before)


@requires_cuda
@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
def test_rope_without_k_and_layout_override(position_dtype):
    torch.manual_seed(0)
    rope = _rope(64, 64, torch.bfloat16, is_neox_style=False)
    q = torch.randn(9, 4, 64, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(100, 109, device="cuda", dtype=position_dtype)
    cos, sin = rope.cos_cached[positions.long()], rope.sin_cached[positions.long()]
    expected = _rotate_reference(q, cos, sin, 64, is_neox_style=True)

    # The DeepSeek-V3.2 indexer applies the GPT-J tables in the NeoX layout.
    rope(positions, q, is_neox_style=True)

    _assert_rotated(q, expected, 64, torch.bfloat16)


@requires_cuda
def test_rope_with_no_tokens_is_a_no_op():
    rope = _rope(128, 128, torch.bfloat16)
    q = torch.empty(0, 4, 128, dtype=torch.bfloat16, device="cuda")
    rope(torch.empty(0, dtype=torch.int64, device="cuda"), q, q.clone())


def _mrope_angles(rope, positions):
    """Per-token angles of MRoPE: frequency ``i`` takes the row of its temporal / height / width position."""
    section = rope.spec.mrope_section
    half = rope.spec.rotary_dim // 2
    axis = torch.zeros(half, dtype=torch.long)
    for i in range(half):
        if rope.spec.mrope_interleaved:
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
def test_mrope_matches_reference(dtype, head_dim, rotary_dim, section, interleaved, q_heads, k_heads, num_tokens):
    torch.manual_seed(0)
    rope = _rope(head_dim, rotary_dim, dtype, mrope_section=section, mrope_interleaved=interleaved)
    q = torch.randn(num_tokens, q_heads * head_dim, dtype=dtype, device="cuda").view(num_tokens, q_heads, head_dim)
    cache_kv = torch.randn(num_tokens, 2 * k_heads, head_dim, dtype=dtype, device="cuda")
    k = cache_kv[:, :k_heads, :]
    positions = torch.randint(0, rope.spec.max_position, (3, num_tokens), device="cuda")
    cos, sin = _mrope_angles(rope, positions)
    expected_q = _rotate_reference(q, cos, sin, rotary_dim, True)
    expected_k = _rotate_reference(k, cos, sin, rotary_dim, True)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, rotary_dim, dtype)
    _assert_rotated(k, expected_k, rotary_dim, dtype)


@requires_cuda
def test_mrope_with_equal_axes_is_plain_rope():
    torch.manual_seed(0)
    mrope = _rope(128, 128, torch.float32, mrope_section=(24, 20, 20), mrope_interleaved=True)
    rope = Rope(
        RopeSpec(head_dim=128, rotary_dim=128, base=10000.0, max_position=4096), mrope.cos_cached, mrope.sin_cached
    )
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
    temporal = _rope(64, 64, dtype, base=1000000.0)
    spatial = _rope(32, 32, dtype)
    rope = MultiAxisRope([temporal, spatial, spatial])
    assert rope.head_dim == 128
    q = torch.randn(21, 8, 128, dtype=dtype, device="cuda")
    k = torch.randn(21, 2, 128, dtype=dtype, device="cuda")
    positions = torch.randint(0, 4096, (3, 21), device="cuda")
    expected_q, expected_k = q.clone(), k.clone()
    for axis, (start, end, part) in enumerate([(0, 64, temporal), (64, 96, spatial), (96, 128, spatial)]):
        cos, sin = part.cos_cached[positions[axis]], part.sin_cached[positions[axis]]
        dim = end - start
        expected_q[..., start:end] = _rotate_reference(q[..., start:end], cos, sin, dim, True)
        expected_k[..., start:end] = _rotate_reference(k[..., start:end], cos, sin, dim, True)

    rope(positions, q, k)

    torch.testing.assert_close(q, expected_q, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k, expected_k, rtol=2e-2, atol=2e-2)


# --------------------------------------------------------------------------------------------
# Pluggable backends: pure PyTorch reference, Triton parity, auto-selection, custom registration
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_torch_backend_matches_reference(device, is_neox_style):
    torch.manual_seed(0)
    spec = RopeSpec(head_dim=80, rotary_dim=40, base=10000.0, max_position=256, is_neox_style=is_neox_style)
    rope = Rope.build(spec, dtype=torch.bfloat16, device=device, backend="torch")
    assert rope.backend.name == "torch"
    q = torch.randn(11, 6, 80, dtype=torch.bfloat16, device=device)
    k = torch.randn(11, 2, 80, dtype=torch.bfloat16, device=device)
    positions = torch.randint(0, 256, (11,), device=device, dtype=torch.int32)
    cos, sin = rope.cos_cached[positions.long()], rope.sin_cached[positions.long()]
    expected_q = _rotate_reference(q, cos, sin, 40, is_neox_style)
    expected_k = _rotate_reference(k, cos, sin, 40, is_neox_style)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, 40, torch.bfloat16)
    _assert_rotated(k, expected_k, 40, torch.bfloat16)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("interleaved", [False, True])
def test_torch_backend_mrope_matches_reference(device, interleaved):
    torch.manual_seed(0)
    spec = RopeSpec(
        head_dim=128,
        rotary_dim=64,
        base=10000.0,
        max_position=256,
        mrope_section=(11, 11, 10),
        mrope_interleaved=interleaved,
    )
    rope = MRope.build(spec, dtype=torch.float32, device=device, backend="torch")
    q = torch.randn(7, 4, 128, dtype=torch.float32, device=device)
    k = torch.randn(7, 2, 128, dtype=torch.float32, device=device)
    positions = torch.randint(0, 256, (3, 7), device=device)

    axis = torch.zeros(32, dtype=torch.long, device=device)
    for i in range(32):
        if interleaved:
            if i % 3 == 1 and i < 33:
                axis[i] = 1
            elif i % 3 == 2 and i < 30:
                axis[i] = 2
        else:
            axis[i] = 0 if i < 11 else (1 if i < 22 else 2)
    rows = positions[axis].T
    channels = torch.arange(32, device=device)
    cos, sin = rope.cos_cached[rows, channels], rope.sin_cached[rows, channels]
    expected_q = _rotate_reference(q, cos, sin, 64, True)
    expected_k = _rotate_reference(k, cos, sin, 64, True)

    rope(positions, q, k)

    _assert_rotated(q, expected_q, 64, torch.float32)
    _assert_rotated(k, expected_k, 64, torch.float32)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_neox_style", [True, False])
def test_triton_and_torch_backends_agree_on_cuda(dtype, is_neox_style):
    torch.manual_seed(7)
    spec = RopeSpec(head_dim=128, rotary_dim=64, base=100000.0, max_position=512, is_neox_style=is_neox_style)
    triton_rope = Rope.build(spec, dtype=dtype, device="cuda", backend="triton")
    torch_rope = Rope.build(spec, dtype=dtype, device="cuda", backend="torch")
    assert triton_rope.backend.name == "triton" and torch_rope.backend.name == "torch"

    q_triton = torch.randn(65, 8, 128, dtype=dtype, device="cuda")
    k_triton = torch.randn(65, 2, 128, dtype=dtype, device="cuda")
    q_torch, k_torch = q_triton.clone(), k_triton.clone()
    positions = torch.randint(0, 512, (65,), device="cuda")

    triton_rope(positions, q_triton, k_triton)
    torch_rope(positions, q_torch, k_torch)

    tol = TOLERANCE[dtype]
    torch.testing.assert_close(q_triton, q_torch, rtol=tol, atol=tol)
    torch.testing.assert_close(k_triton, k_torch, rtol=tol, atol=tol)


def test_backend_auto_selection_and_custom_registration(monkeypatch):
    monkeypatch.delenv("LIGHTLLM_ROPE_BACKEND", raising=False)
    monkeypatch.setattr(ROPE_BACKENDS, "_entries", dict(ROPE_BACKENDS._entries))
    monkeypatch.setattr(ROPE_BACKENDS, "_instances", dict(ROPE_BACKENDS._instances))

    assert "torch" in registered_backends() and "triton" in registered_backends()
    assert get_backend(device="cpu").name == "torch"
    if torch.cuda.is_available():
        assert get_backend(device="cuda").name == "triton"

    calls = []

    class DummyChipBackend(RopeBackend):
        name = "dummy_chip"
        default_device = "cpu"

        def prepare_tables(self, cos, sin, spec, dtype, device=None):
            # Example custom table packing (e.g., duplicating half-dim tables for NPU kernels).
            return torch.cat([cos, cos], dim=-1).to(dtype=dtype), torch.cat([sin, sin], dim=-1).to(dtype=dtype)

        def apply_rope(self, q, k, cos, sin, positions, rotary_dim, is_neox_style=True):
            calls.append(("rope", q.shape, cos.shape, rotary_dim, is_neox_style))

    # Minimal Day-1 backend: registers for "npu" with priority 10 and omits apply_mrope (falls back to torch).
    register_backend("dummy_chip", DummyChipBackend, device_types=("npu",), priority=10)
    assert "dummy_chip" in registered_backends()
    assert get_backend(device="npu").name == "dummy_chip"
    assert get_backend(device="cpu").name == "torch"
    with pytest.raises(ValueError, match="already registered"):
        register_backend("dummy_chip", DummyChipBackend)

    monkeypatch.setenv("LIGHTLLM_ROPE_BACKEND", "dummy_chip")
    assert get_backend().name == "dummy_chip"

    spec = RopeSpec(head_dim=64, rotary_dim=64, base=10000.0, max_position=16)
    rope = Rope.build(spec, dtype=torch.float32)
    assert rope.backend.name == "dummy_chip"
    assert rope.cos_cached.shape == (16, 64) and rope.sin_cached.shape == (16, 64)

    q = torch.empty(4, 2, 64)
    rope(torch.arange(4), q)
    assert calls == [("rope", (4, 2, 64), (16, 64), 64, True)]

    # Verify default apply_mrope fallback works when a new chip backend only implements apply_rope.
    mrope_spec = RopeSpec(head_dim=64, rotary_dim=64, base=10000.0, max_position=16, mrope_section=(12, 10, 10))
    mrope = MRope(
        mrope_spec,
        torch.ones(16, 32, dtype=torch.float32),
        torch.zeros(16, 32, dtype=torch.float32),
        backend="dummy_chip",
    )
    q_m, k_m = torch.randn(4, 2, 64), torch.randn(4, 1, 64)
    q_m_before = q_m.clone()
    mrope(torch.zeros((3, 4), dtype=torch.long), q_m, k_m)
    torch.testing.assert_close(q_m, q_m_before)


def test_rope_package_has_no_upward_or_triton_imports():
    code = (
        "import sys, lightllm.common.rope\n"
        "forbidden = ('triton', 'lightllm.models', 'lightllm.common.basemodel', 'lightllm.utils.envs_utils')\n"
        "found = [m for m in sys.modules if m.startswith(forbidden)]\n"
        "assert not found, f'unexpected imports: {found}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
