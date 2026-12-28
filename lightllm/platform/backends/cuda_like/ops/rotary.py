from lightllm.common.rope.kernels.rope import rope_fwd
from lightllm.platform.ops.rotary import RotaryOps
from lightllm.platform.plugin.ops import register_ops

register_ops(
    group=RotaryOps,
    platforms=("cuda", "musa"),
    rotary_emb=rope_fwd,
)
