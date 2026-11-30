import os

import torch


def require_positive(att_config: object, *fields: str) -> None:
    """Reject an att config whose named integer fields are not positive."""
    invalid = {name: getattr(att_config, name) for name in fields if getattr(att_config, name) <= 0}
    if invalid:
        raise ValueError(f"{type(att_config).__name__} fields must be positive, got {invalid}")


def configure_flashinfer_jit_arch() -> None:
    """Point FlashInfer's JIT compilation at the current device's architecture."""
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}.{minor}"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{arch}{'+PTX' if arch == '9.0' else ''}"
