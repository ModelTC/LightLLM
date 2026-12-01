# SPDX-License-Identifier: Apache-2.0

"""Import FlashKDA's prefill kernel for a FlashKDA prefill backend."""

from typing import Callable


def import_flash_kda_fwd() -> Callable:
    """Import FlashKDA's fwd; the ImportError says how to install it."""
    try:
        from flash_kda import fwd
    except (ImportError, OSError) as exc:
        raise ImportError(
            "The flashkda prefill backend requires FlashKDA. Install it with "
            "`pip install --no-build-isolation git+https://github.com/MoonshotAI/FlashKDA.git` "
            "and build it for the current GPU and PyTorch/CUDA versions."
        ) from exc
    return fwd
