from lightllm.models.llama.triton_kernel.silu_and_mul import silu_and_mul_fwd
from lightllm.platform.ops.act import ActOps
from lightllm.platform.plugin.ops import register_ops

register_ops(
    group=ActOps,
    platforms=("cuda", "musa"),
    silu_and_mul=silu_and_mul_fwd,
)
