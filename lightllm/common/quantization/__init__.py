import os
import yaml
import collections
from .registry import QUANTMETHODS
from .w8a8 import *
from .w8a8gx import *
from .deepgemm import *
from .awq import *
from .no_quant import *
from lightllm.utils.log_utils import init_logger
from lightllm.utils.device_utils import is_sm100_gpu

logger = init_logger(__name__)

EXPERT_DTYPE_TO_QUANT_TYPE = {
    "fp8": "fp8w8a8-b128-deepgemm",
    "fp4": "fp4fp8-b32-deepgemm",
}
SUPPORTED_EXPERT_DTYPES = tuple(EXPERT_DTYPE_TO_QUANT_TYPE)


class Quantcfg:
    def __init__(self, network_config, quant_type="none", custom_cfg_path=None, expert_dtype=None):
        self.layer_num = network_config["n_layer"]
        self.quant_type = quant_type
        self.start_args_expert_dtype = expert_dtype
        self.config_expert_dtype = network_config.get("expert_dtype", None)
        # Parse quant_cfg first so model config only fills missing per-layer fused_moe entries;
        # an explicit startup argument is applied afterward and overrides every layer.
        self._parse_custom_cfg(custom_cfg_path)
        self._parse_network_config(network_config)

    def _get_expert_quant_type(self, expert_dtype):
        quant_type = EXPERT_DTYPE_TO_QUANT_TYPE.get(expert_dtype)
        if quant_type is None:
            raise ValueError(
                f"unsupported expert_dtype `{expert_dtype}`; expected one of {list(SUPPORTED_EXPERT_DTYPES)}"
            )
        if expert_dtype == "fp4" and not is_sm100_gpu():
            raise RuntimeError("expert_dtype `fp4` requires an SM100 GPU; please use `fp8` on non-SM100 GPUs.")
        return quant_type

    def _parse_network_config(self, network_config):
        hf_quantization_config = network_config.get("quantization_config", None)
        if hf_quantization_config is None:
            self.quantized_weight = False
            self.static_activation = False
            self.hf_quantization_config = None
            self._mapping_expert_quant_method()
            return
        self.quantized_weight = True
        activation_scheme = network_config.get("activation_scheme", "dynamic")
        self.static_activation = activation_scheme == "static"
        self.hf_quantization_config = hf_quantization_config
        if hf_quantization_config.get("scale_fmt") == "ue8m0":
            os.environ["LIGHTLLM_USE_UE8M0_SCALES"] = "1"
        self.hf_quantization_method = hf_quantization_config["quant_method"]
        self._mapping_quant_method()

    def _mapping_expert_quant_method(self):
        expert_dtype = self.start_args_expert_dtype or self.config_expert_dtype
        if expert_dtype is None:
            return

        target = self._get_expert_quant_type(expert_dtype)
        for layer_num in range(self.layer_num):
            layer_quant_cfg = self.quant_cfg[layer_num]
            if self.start_args_expert_dtype is not None:
                # 优先级 1：启动参数显式指定 expert_dtype，覆盖其他来源的配置。
                layer_quant_cfg["fused_moe"] = target
            elif "fused_moe" in layer_quant_cfg:
                # 优先级 2：未指定启动参数时，保留 quant_cfg 中已有的逐层配置。
                continue
            else:
                # 优先级 3：前两个来源均未指定时，使用 config.json 中的 expert_dtype。
                layer_quant_cfg["fused_moe"] = target

        source = "startup arguments" if self.start_args_expert_dtype is not None else "model config"
        logger.info(
            f"select fused_moe quant way from {source} expert_dtype=`{expert_dtype}`: {target}; "
            "priority is startup arguments > quant_cfg > model config."
        )

    def _has_custom_layer_quant_cfg(self):
        return any(
            any(layer_quant_type != "none" for layer_quant_type in layer_cfg.values())
            for layer_cfg in self.quant_cfg.values()
        )

    def _mapping_quant_method(self):
        if self.hf_quantization_method == "fp8":
            block_size = self.hf_quantization_config.get("weight_block_size", None)
            normalized_block_size = list(block_size) if isinstance(block_size, (list, tuple)) else block_size
            if block_size is not None and normalized_block_size not in ([32, 32], [128, 128]):
                self.quantized_weight = False
                raise ValueError(
                    f"Unsupported fp8 weight_block_size `{block_size}` in quantization_config; "
                    "expected [32, 32] or [128, 128]."
                )

            if self.quant_type == "none":
                if normalized_block_size == [32, 32]:
                    self.quant_type = "fp8w8a8-b32-triton"
                    logger.info(f"select fp8w8a8-b32 quant way: {self.quant_type}")
                elif normalized_block_size == [128, 128]:
                    from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM

                    if HAS_DEEPGEMM:
                        self.quant_type = "fp8w8a8-b128-deepgemm"
                    else:
                        self.quant_type = "fp8w8a8-b128-vllm"
                    logger.info(f"select fp8w8a8-b128 quant way: {self.quant_type}")
            elif normalized_block_size is not None:
                quant_method = QUANTMETHODS.get(self.quant_type)
                method_block_size = getattr(quant_method, "block_size", None)
                if method_block_size is None or [method_block_size, method_block_size] != normalized_block_size:
                    self.quantized_weight = False
                    raise ValueError(
                        f"Explicit quant_type `{self.quant_type}` is incompatible with fp8 "
                        f"weight_block_size `{block_size}` in quantization_config."
                    )

            self._mapping_expert_quant_method()
            if self.quant_type == "none" and not self._has_custom_layer_quant_cfg():
                self.quantized_weight = False
                raise ValueError(
                    "Missing `weight_block_size` in fp8 quantization_config; expected [32, 32] or [128, 128], "
                    "or specify a compatible --quant_type / --quant_cfg explicitly."
                )

        elif self.hf_quantization_method == "awq":
            self.quant_type = "awq"
            if is_awq_marlin_compatible(self.hf_quantization_config):
                self.quant_type = "awq_marlin"
            logger.info(f"select awq quant way: {self.quant_type}")
        else:
            self._mapping_expert_quant_method()
            if self.quant_type == "none" and not self._has_custom_layer_quant_cfg():
                self.quantized_weight = False
                raise NotImplementedError(
                    f"Unsupported quant_method `{self.hf_quantization_method}` in quantization_config "
                    "without an explicit --quant_type / --quant_cfg override."
                )

    def _parse_custom_cfg(self, custom_cfg_path):
        self.quant_cfg = collections.defaultdict(dict)
        if custom_cfg_path is None:
            return

        with open(custom_cfg_path, "r") as file:
            data = yaml.safe_load(file)

        self.quant_type = data["quant_type"]
        for layer_quant_cfg in data.get("mix_bits", []):
            name = layer_quant_cfg["name"]
            layer_nums = layer_quant_cfg.get("layer_nums", range(self.layer_num))
            layer_quant_type = layer_quant_cfg["quant_type"]
            for layer_num in layer_nums:
                self.quant_cfg[layer_num].update({name: layer_quant_type})

    def get_quant_type(self, layer_num, name):
        layer_config = self.quant_cfg.get(layer_num, None)
        if layer_config is None:
            return self.quant_type
        quant_type = layer_config.get(name, self.quant_type)
        return quant_type

    def get_quant_method(self, layer_num, name):
        quant_type = self.get_quant_type(layer_num, name)
        quant_method = QUANTMETHODS.get(quant_type)
        quant_method.hf_quantization_config = self.hf_quantization_config
        return quant_method
