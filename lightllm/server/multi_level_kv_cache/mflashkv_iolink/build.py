"""Build script for libmflashkv_bridge.so (CUDA loopback or DOCA 3.4 MFlashKV)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

THIS_DIR = Path(__file__).resolve().parent
SRC_FILE = THIS_DIR / "csrc" / "mflashkv_bridge.cu"
DEFAULT_OUTPUT = THIS_DIR / "libmflashkv_bridge.so"


def detect_cuda_arch() -> str:
    """Detect GPU compute capability via torch if available, defaulting to sm_90 (H100/H200)."""
    env_arch = os.environ.get("MFLASHKV_CUDA_ARCH")
    if env_arch:
        return env_arch
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_90"


def build_bridge(
    output: Path = DEFAULT_OUTPUT,
    *,
    cuda_home: Optional[str] = None,
    arch: Optional[str] = None,
    with_doca: bool = False,
    mflashkv_root: Optional[str] = None,
    mflashkv_lib: Optional[str] = None,
    doca_root: str = "/opt/mellanox/doca",
    verbose: bool = True,
) -> Path:
    cuda_home = cuda_home or os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = shutil.which("nvcc") or os.path.join(cuda_home, "bin", "nvcc")
    if not os.path.exists(nvcc):
        raise FileNotFoundError(f"nvcc not found (checked PATH and {nvcc})")

    arch = arch or detect_cuda_arch()
    compute = arch.replace("sm_", "compute_")

    cmd: List[str] = [
        nvcc,
        "-std=c++17",
        "-O2",
        "-shared",
        f"-gencode=arch={compute},code={arch}",
        f"-gencode=arch={compute},code={compute}",
        "-Xcompiler=-fPIC,-Wall,-Wextra",
        str(SRC_FILE),
    ]

    if with_doca:
        if not mflashkv_root or not mflashkv_lib:
            raise ValueError("with_doca=True requires --mflashkv-root and --mflashkv-lib")
        cmd.extend(
            [
                "-DMFLASHKV_WITH_DOCA=1",
                "-DDOCA_ALLOW_EXPERIMENTAL_API",
                f"-I{os.path.join(mflashkv_root, 'include')}",
                f"-I{os.path.join(doca_root, 'include')}",
                mflashkv_lib,
                f"-L{os.path.join(doca_root, 'lib', 'x86_64-linux-gnu')}",
                f"-Xlinker=-rpath,{os.path.join(doca_root, 'lib', 'x86_64-linux-gnu')}",
                "-ldoca_verbs",
                "-ldoca_common",
                "-libverbs",
                "-lmlx5",
                "-lcuda",
            ]
        )

    cmd.extend(["-lcudart", "-o", str(output)])

    if verbose:
        print("[mflashkv_iolink] Building:", " ".join(cmd), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Build LightLLM MFlashKV IoLink CUDA bridge")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cuda-home", type=str, default=None)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--with-doca", action="store_true")
    parser.add_argument("--mflashkv-root", type=str, default=os.environ.get("MFLASHKV_ROOT"))
    parser.add_argument("--mflashkv-lib", type=str, default=os.environ.get("MFLASHKV_LIB"))
    parser.add_argument("--doca-root", type=str, default=os.environ.get("DOCA_ROOT", "/opt/mellanox/doca"))
    args = parser.parse_args()

    out = build_bridge(
        output=args.output,
        cuda_home=args.cuda_home,
        arch=args.arch,
        with_doca=args.with_doca,
        mflashkv_root=args.mflashkv_root,
        mflashkv_lib=args.mflashkv_lib,
        doca_root=args.doca_root,
    )
    print(f"[mflashkv_iolink] Built {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
