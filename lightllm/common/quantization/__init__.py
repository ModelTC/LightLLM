import yaml
import collections
from .registry import QUANTMETHODS
from .w8a8 import *
from .w8a8gx import *
from .humming import HUMMING_FP4_QUANT_METHOD, HUMMING_FP8_QUANT_METHOD
from .deepgemm import *
from .awq import *
from .no_quant import *
from lightllm.utils.log_utils import init_logger
from lightllm.utils.device_utils import is_sm90_gpu, is_sm100_gpu

logger = init_logger(__name__)

EXPERT_DTYPE_TO_QUANT_TYPE = {
    "fp8": "fp8w8a8-b128-deepgemm",
    "fp4": "fp4fp8-b32-deepgemm",
    "mxfp4": "mxfp4w4a16-b32-marlin",
}
SUPPORTED_EXPERT_DTYPES = tuple(EXPERT_DTYPE_TO_QUANT_TYPE)


class Quantcfg:
    def __init__(
        self,
        network_config,
        quant_type="none",
        custom_cfg_path=None,
        expert_dtype=None,
        *,
        enable_ep_moe=False,
        ep_moe_backend="auto",
        prefill_b128=False,
        prefill_dense_b128=False,
    ):
        self.prefill_b128 = prefill_b128
        self.layer_num = network_config["n_layer"]
        self.quant_type = quant_type
        self.start_args_expert_dtype = expert_dtype
        self.config_expert_dtype = network_config.get("expert_dtype", None)
        self.model_type = network_config.get("model_type", None)
        self.use_humming = ep_moe_backend == "deepep_v2_humming"
        if self.use_humming and (not enable_ep_moe or self.model_type != "deepseek_v41"):
            raise ValueError("Humming EP MoE requires DeepSeek-V4.1 with --enable_ep_moe")
        if (
            self.model_type == "deepseek_v41"
            and "fp4" in (self.config_expert_dtype, self.start_args_expert_dtype)
            and not self.use_humming
            and not (enable_ep_moe and is_sm100_gpu())
        ):
            if self.config_expert_dtype == "fp4":
                self.config_expert_dtype = "mxfp4"
            if self.start_args_expert_dtype == "fp4":
                self.start_args_expert_dtype = "mxfp4"
        # Parse quant_cfg first so model config only fills missing per-layer fused_moe entries;
        # an explicit startup argument is applied afterward and overrides every layer.
        self._parse_custom_cfg(custom_cfg_path)
        self._parse_network_config(network_config)
        if prefill_dense_b128:
            if self.quant_type != MXFP8_SM90_LINEAR_QUANT_METHOD or self.model_type != "deepseek_v41":
                raise ValueError("Step927 dense block-FP8 requires a DeepSeek-V4.1 MXFP8 checkpoint on SM90")
            for layer_num in range(self.layer_num):
                for name in ("wq_a", "wq_b", "wo_b"):
                    self.quant_cfg[layer_num].setdefault(name, STEP927_DENSE_B128_G16)
            logger.info(f"Prefill attention projections default to {STEP927_DENSE_B128_G16}")

    def _get_expert_quant_type(self, expert_dtype):
        quant_config = self.hf_quantization_config or {}
        if quant_config.get("quant_method") == "mxfp8":
            if expert_dtype != "fp8":
                raise ValueError("MXFP8 checkpoints require expert_dtype=fp8")
            if self.quant_type == MXFP8_SM90_LINEAR_QUANT_METHOD:
                if self.use_humming and self.prefill_b128:
                    return STEP927_POW2_B128_MOE_QUANT_METHOD
                return HUMMING_FP8_QUANT_METHOD if self.use_humming else FP8_MOE_B32_QUANT_METHOD
            return MXFP8_MOE_QUANT_METHOD
        expert_block_size = quant_config.get("expert_weight_block_size")
        if expert_block_size == [1, 32]:
            if expert_dtype != "fp8" or quant_config.get("scale_fmt") != "ue8m0":
                raise ValueError("expert_weight_block_size [1, 32] requires FP8 experts with UE8M0 scales")
            return HUMMING_FP8_QUANT_METHOD if self.use_humming else FP8_MOE_B32_QUANT_METHOD
        if self.use_humming:
            if expert_dtype in ("fp4", "mxfp4") and quant_config.get("scale_fmt") == "ue8m0":
                return HUMMING_FP4_QUANT_METHOD
            raise ValueError("Humming EP MoE requires a 1x32 FP8 or MXFP4 checkpoint with UE8M0 scales")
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
        self.hf_quantization_method = hf_quantization_config["quant_method"]
        self._mapping_quant_method()

    def _mapping_expert_quant_method(self):
        expert_dtype = self.start_args_expert_dtype or self.config_expert_dtype
        if expert_dtype is None:
            return
        if (
            self.start_args_expert_dtype is None
            and self.config_expert_dtype == "fp4"
            and self.model_type == "deepseek_v4"
        ):
            expert_dtype = "mxfp4"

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

    def _mapping_quant_method(self):
        if self.hf_quantization_method == "fp8":
            block_size = self.hf_quantization_config.get("weight_block_size", None)
            if block_size == [32, 32] and self.quant_type != "fp8w8a8-b32-deepgemm":
                self.quant_type = "fp8w8a8-b32-triton"
            if block_size == [128, 128]:
                from lightllm.common.quantization.deepgemm import HAS_DEEPGEMM

                if HAS_DEEPGEMM:
                    self.quant_type = "fp8w8a8-b128-deepgemm"
                else:
                    self.quant_type = "fp8w8a8-b128-vllm"
                logger.info(f"select fp8w8a8-b128 quant way: {self.quant_type}")
            self._mapping_expert_quant_method()
            if (
                self.use_humming
                and self.model_type == "deepseek_v41"
                and block_size == [32, 32]
                and self.hf_quantization_config.get("scale_fmt") == "ue8m0"
            ):
                for layer_num in range(self.layer_num):
                    self.quant_cfg[layer_num].setdefault("wq_a", "fp8w8a8-b32-humming")
        elif self.hf_quantization_method == "mxfp8":
            block_size = self.hf_quantization_config.get("weight_block_size")
            scale_fmt = self.hf_quantization_config.get("scale_fmt")
            if block_size != [1, 32] or scale_fmt != "ue8m0":
                raise ValueError("MXFP8 requires weight_block_size [1, 32] and UE8M0 scales")
            if is_sm100_gpu():
                self.quant_type = MXFP8_LINEAR_QUANT_METHOD
            elif is_sm90_gpu():
                self.quant_type = MXFP8_SM90_LINEAR_QUANT_METHOD
            else:
                raise ValueError("MXFP8 requires SM90 or SM100")
            self._mapping_expert_quant_method()
        elif self.hf_quantization_method == "awq":
            self.quant_type = "awq"
            if is_awq_marlin_compatible(self.hf_quantization_config):
                self.quant_type = "awq_marlin"
            logger.info(f"select awq quant way: {self.quant_type}")
        else:
            # TODO: more quant method
            pass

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
        if self.quant_type == MXFP8_SM90_LINEAR_QUANT_METHOD and name == "fused_moe":
            quant_method.weight_scale_suffix = "weight_scale"
        return quant_method
