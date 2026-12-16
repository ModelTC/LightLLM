import subprocess
import sys

import pytest


@pytest.mark.parametrize("first", ["quantization", "basemodel"])
def test_quantization_and_basemodel_import_order(first):
    # Run in a clean interpreter so previously collected tests cannot mask a cycle.
    code = f"""
import lightllm.common.{first}
from lightllm.common.quantization import Quantcfg
from lightllm.common.basemodel import TransformerLayerWeight

cfg = Quantcfg({{"n_layer": 1}}, quant_type="fp8w8a8-b128-triton")
assert cfg.get_quant_method(0, "q_proj").method_name == "fp8w8a8-b128-triton"
"""
    subprocess.run([sys.executable, "-c", code], check=True)
