"""Backend validation with subprocess isolation and ground truth checks."""

import multiprocessing as mp
import os
import torch
from lightllm.platform import HardwareBackendRuntime, get_device, get_runtime
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)

_VALIDATION_TIMEOUT = 30 * 60  # 30 minutes


def _compute_ground_truth(q, k, v, is_causal=True):
    """Ground truth using PyTorch SDPA."""
    with torch.no_grad():
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


def _validate_fa3():
    """Validate FA3 with ground truth."""
    from lightllm.utils.device_utils import is_hopper
    from lightllm.utils.sgl_utils import flash_attn_varlen_func

    if not is_hopper():
        return False, "Not a Hopper GPU"
    if flash_attn_varlen_func is None:
        return False, "flash_attn_varlen_func is None"

    batch, heads, seq, dim = 1, 4, 8, 64
    runtime: HardwareBackendRuntime = get_runtime()
    device: torch.device = runtime.target_device()
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device=device)
    v = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device=device)

    expected = _compute_ground_truth(q, k, v)

    q_flat = q.transpose(1, 2).reshape(batch * seq, heads, dim)
    k_flat = k.transpose(1, 2).reshape(batch * seq, heads, dim)
    v_flat = v.transpose(1, 2).reshape(batch * seq, heads, dim)
    cu_seqlens = torch.arange(0, batch * seq + 1, seq, dtype=torch.int32, device=device)

    out = flash_attn_varlen_func(
        q=q_flat,
        k=k_flat,
        v=v_flat,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=seq,
        max_seqlen_k=seq,
        softmax_scale=1.0 / (dim ** 0.5),
        causal=True,
    )
    out = out.reshape(batch, seq, heads, dim).transpose(1, 2)
    runtime.synchronize()

    if not torch.allclose(out, expected, rtol=1e-2, atol=1e-2):
        return (
            False,
            f"Output mismatch: max diff {(out - expected).abs().max().item():.6f}",
        )
    return True, None


def _validate_triton():
    """Validate Triton with softmax ground truth."""
    import triton
    import triton.language as tl

    @triton.jit
    def _softmax_kernel(input_ptr, output_ptr, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(input_ptr + row * n_cols + offs, mask=mask, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        num = tl.exp(x)
        out = num / tl.sum(num, axis=0)
        tl.store(output_ptr + row * n_cols + offs, out, mask=mask)

    rows, cols = 32, 64
    runtime: HardwareBackendRuntime = get_runtime()
    x = torch.randn(rows, cols, dtype=torch.float32, device=runtime.target_device())
    expected = torch.softmax(x, dim=-1)
    out = torch.empty_like(x)

    _softmax_kernel[(rows,)](x, out, cols, BLOCK=triton.next_power_of_2(cols))
    runtime.synchronize()

    if not torch.allclose(out, expected, rtol=1e-3, atol=1e-3):
        return (
            False,
            f"Output mismatch: max diff {(out - expected).abs().max().item():.6f}",
        )
    return True, None


def _validate_xformers():
    """Validate Xformers Attn with ground truth."""
    try:
        runtime: HardwareBackendRuntime = get_runtime()
        if not runtime.is_available():
            return False, f"{runtime.device_type.upper()} not available"

        import xformers.ops as xformers_ops
        from xformers.ops import fmha
    except Exception as e:
        return False, f"xformers import failed: {type(e).__name__}: {e}"

    batch, heads, seq, dim = 1, 4, 8, 64
    dtype = torch.bfloat16
    device: torch.device = runtime.target_device()

    q = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)
    k = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)
    v = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)

    expected = _compute_ground_truth(q, k, v, is_causal=False)

    q_bmhd = q.transpose(1, 2).contiguous()  # (B, seq, heads, dim)
    k_bmhd = k.transpose(1, 2).contiguous()
    v_bmhd = v.transpose(1, 2).contiguous()

    try:
        out = xformers_ops.memory_efficient_attention(q_bmhd, k_bmhd, v_bmhd, p=0.0)
    except Exception as e:
        return False, f"xformers attention run failed: {type(e).__name__}: {e}"

    out = out.transpose(1, 2).contiguous()

    if not torch.allclose(out, expected, rtol=1e-2, atol=1e-2):
        return (
            False,
            f"Output mismatch: max diff {(out - expected).abs().max().item():.6f}",
        )

    return True, None


def _validate_sdpa():
    """Validate SDPA Attn with ground truth."""
    try:
        import torch
        from torch.nn.functional import scaled_dot_product_attention
    except Exception as e:
        return False, f"SDPA import failed: {type(e).__name__}: {e}"

    batch, heads, seq, dim = 1, 4, 8, 64
    dtype = torch.bfloat16
    device: torch.device = get_device()

    q = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)
    k = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)
    v = torch.randn(batch, heads, seq, dim, dtype=dtype, device=device)

    expected = _compute_ground_truth(q, k, v, is_causal=False)

    out = scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

    if not torch.allclose(out, expected, rtol=1e-2, atol=1e-2):
        return (
            False,
            f"Output mismatch: max diff {(out - expected).abs().max().item():.6f}",
        )

    return True, None


def _run_in_subprocess(backend_name, pipe):
    """Run validation in subprocess with suppressed output."""
    import sys

    # Redirect stdout/stderr to /dev/null to suppress verbose error messages
    devnull = open(os.devnull, "w")
    sys.stdout = devnull
    sys.stderr = devnull

    try:
        if backend_name == "fa3":
            success, err = _validate_fa3()
        elif backend_name == "xformers":
            success, err = _validate_xformers()
        elif backend_name == "sdpa":
            success, err = _validate_sdpa()
        elif backend_name == "triton":
            success, err = _validate_triton()
        else:
            success, err = False, f"Unknown backend: {backend_name}"
        pipe.send((success, err))
    except Exception as e:
        pipe.send((False, str(e)))
    finally:
        devnull.close()


def _validate(backend_name: str) -> bool:
    """Validate backend in subprocess with ground truth check."""
    try:
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=False)
        logger.info(f"Validating {backend_name} backend start, please wait ...")
        proc = ctx.Process(target=_run_in_subprocess, args=(backend_name, child))
        proc.start()
        proc.join(timeout=_VALIDATION_TIMEOUT)

        if proc.is_alive():
            proc.kill()
            proc.join()
            logger.warning(f"{backend_name} validation timed out")
            return False

        if proc.exitcode != 0:
            logger.warning(f"{backend_name} validation crashed (exit {proc.exitcode})")
            return False

        if parent.poll():
            success, err = parent.recv()
            if success:
                logger.info(f"{backend_name} validated")
                return True
            logger.warning(f"{backend_name} validation failed: {str(err)[0:88]}")
        return False

    except Exception as e:
        logger.warning(f"{backend_name} validation error: {e}")
        return False
