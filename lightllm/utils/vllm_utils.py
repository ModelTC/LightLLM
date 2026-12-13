import torch
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)
try:
    if torch.cuda.is_available() and not torch.cuda.is_initialized():
        torch.cuda.init()
    from vllm import _custom_ops as ops

    vllm_ops = ops
    HAS_VLLM = True
    cutlass_scaled_mm = torch.ops._C.cutlass_scaled_mm

except:
    HAS_VLLM = False
    cutlass_scaled_mm = None
    vllm_ops = None
    logger.warning(
        "vllm is not installed, you can't use the api of it. \
                   You can solve it by running `pip install vllm`."
    )


# Some vLLM releases expose row top-k only through the registered Torch operator.
top_k_per_row_decode = getattr(vllm_ops, "top_k_per_row_decode", None)
if top_k_per_row_decode is None and HAS_VLLM:
    top_k_per_row_decode = getattr(torch.ops._C, "top_k_per_row_decode", None)
