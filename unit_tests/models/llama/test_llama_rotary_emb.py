import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

# Load the standalone kernel without importing the inference server dependencies.
_kernel_path = Path(__file__).resolve().parents[3] / "lightllm/models/llama/triton_kernel/rotary_emb.py"
_spec = importlib.util.spec_from_file_location("llama_rotary_emb", _kernel_path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
rotary_emb_fwd = _module.rotary_emb_fwd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _reference(x, cos, sin, rotary_dim):
    half = rotary_dim // 2
    x0, x1 = x[..., :half].float(), x[..., half:rotary_dim].float()
    c, s = cos[:, None, :].float(), sin[:, None, :].float()
    result = x.clone()
    result[..., :half] = x0 * c - x1 * s
    result[..., half:rotary_dim] = x0 * s + x1 * c
    return result


def _make_input(tokens, heads, head_dim, dtype, strided, packed_kv=False):
    stored_heads = heads * (2 if packed_kv else 1)
    if strided:
        storage = torch.randn(tokens + 2, stored_heads + 1, head_dim * 2, device="cuda", dtype=dtype)
        view = storage[1:-1, :heads, ::2]
    else:
        storage = torch.randn(tokens, stored_heads, head_dim, device="cuda", dtype=dtype)
        view = storage[:, :heads, :]
    return storage, view


def _assert_result(storage, before, result, expected, rotary_dim, strided):
    # Arithmetic is evaluated in FP32, then rounded to the input dtype.
    tolerance = 2e-2 if result.dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(result, expected, atol=tolerance, rtol=tolerance)

    # Verify the unrotated suffix, packed V heads, guards and stride gaps exactly.
    written = torch.zeros_like(storage, dtype=torch.bool)
    if strided:
        written[1:-1, : result.shape[1], : rotary_dim * 2 : 2] = True
    else:
        written[:, : result.shape[1], :rotary_dim] = True
    torch.testing.assert_close(storage[~written], before[~written], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strided_sin", [False, True], ids=["contiguous_sin", "strided_sin"])
@pytest.mark.parametrize(
    "head_dim,partial_rotary_factor",
    [
        (80, 0.25),
        (160, 0.25),  # StableLM-2-12B: 5120 hidden / 32 heads, 40 rotary dimensions.
        (96, 1.0),
        (128, 0.5),
        (128, 1.0),
    ],
)
@pytest.mark.parametrize(
    "tokens,q_heads,k_heads,strided",
    [(1, 32, 8, False), (17, 5, 3, True), (17, 5, None, True)],
)
def test_rotary_matches_reference(
    dtype, strided_sin, head_dim, partial_rotary_factor, tokens, q_heads, k_heads, strided
):
    torch.manual_seed(42)
    rotary_dim = int(head_dim * partial_rotary_factor)
    q_storage, q = _make_input(tokens, q_heads, head_dim, dtype, strided)
    q_before = q_storage.clone()

    # Keep caches at their exact logical width so padded lanes need a load mask.
    angles = torch.randn(tokens, rotary_dim // 2, device="cuda", dtype=torch.float32)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    if strided_sin:
        # Keep cos contiguous while giving sin independent sequence and dimension strides.
        sin_storage = torch.full((tokens, rotary_dim), float("nan"), device="cuda", dtype=dtype)
        sin_storage[:, ::2] = sin
        sin = sin_storage[:, ::2]
        assert cos.is_contiguous() and sin.stride() != cos.stride()
    q_expected = _reference(q, cos, sin, rotary_dim)

    k = None
    if k_heads is not None:
        k_storage, k = _make_input(tokens, k_heads, head_dim, dtype, strided, packed_kv=True)
        k_before = k_storage.clone()
        k_expected = _reference(k, cos, sin, rotary_dim)

    rotary_emb_fwd(q, k, cos, sin, partial_rotary_factor)

    _assert_result(q_storage, q_before, q, q_expected, rotary_dim, strided)
    if k is not None:
        _assert_result(k_storage, k_before, k, k_expected, rotary_dim, strided)


@pytest.mark.parametrize("head_dim,partial_rotary_factor", [(80, 0), (80, -0.5), (80, 1.5), (6, 0.5)])
def test_invalid_rotary_dimension(head_dim, partial_rotary_factor):
    q = torch.empty(1, 1, head_dim, device="cuda", dtype=torch.float16)
    cos = torch.empty(1, head_dim, device="cuda", dtype=torch.float16)
    with pytest.raises(AssertionError, match="rotary dimension"):
        rotary_emb_fwd(q, None, cos, cos, partial_rotary_factor)
