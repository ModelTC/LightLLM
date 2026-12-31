import json
import os
from typing import TYPE_CHECKING, Any, Dict, Optional, List

if TYPE_CHECKING:
    from lightllm.server.core.objs.start_args_type import StartArgs

from functools import lru_cache
from .envs_utils import get_env_start_args, cpu_cache_need_store_bounded_state
from lightllm.utils.log_utils import init_logger

logger = init_logger(__name__)


def get_config_json(model_path: str):
    with open(os.path.join(model_path, "config.json"), "r") as file:
        json_obj = json.load(file)
    return json_obj


def get_generation_config_dict(model_path: str) -> Dict[str, Any]:
    from transformers import GenerationConfig

    generation_cfg = GenerationConfig.from_pretrained(model_path, trust_remote_code=True)
    if get_model_type(model_path) in ("deepseek_v4", "deepseek_v41"):
        return {key: value for key, value in generation_cfg.to_diff_dict().items() if value is not None}
    return generation_cfg.to_dict()


def validate_kv_cache_config(args: "StartArgs") -> None:
    """Validate dynamic KV encoding once the model's compute dtype is resolved."""
    if args.llm_kv_type != "nvfp4kv":
        return
    if args.kv_quant_calibration_config_path is not None:
        raise ValueError("nvfp4kv uses dynamic scales and does not accept a calibration file")
    if args.data_type not in ("bf16", "bfloat16", "fp16", "float16"):
        raise ValueError("nvfp4kv requires float16 or bfloat16")


def auto_set_page_size(args) -> None:
    """Select the model's default KV page size."""
    if args.page_size == 1 and get_model_type(args.model_dir) in ("deepseek_v4", "deepseek_v41"):
        args.page_size = 256


def auto_set_cpu_cache_token_page_size(args, is_hybrid_model: bool) -> None:
    """Select CPU cache page sizes for Decode KV or model checkpoints."""
    if not args.enable_cpu_cache:
        return

    if is_hybrid_model and cpu_cache_need_store_bounded_state(args):
        args.cpu_cache_token_page_size = args.linear_att_hash_page_size * args.linear_att_page_block_num
        logger.info(f"set cpu_cache_token_page_size to {args.cpu_cache_token_page_size} for hybrid att model")
    elif args.cpu_cache_token_page_size is None:
        if args.run_mode == "decode":
            default_page_size = 2048
            args.cpu_cache_token_page_size = (default_page_size + args.page_size - 1) // args.page_size * args.page_size
        else:
            args.cpu_cache_token_page_size = 256


def get_running_max_req_size_per_dp(args) -> int:
    """Return the request capacity for one local DP rank."""
    if args.running_max_req_size < 1:
        raise ValueError("running_max_req_size must be >= 1")

    local_dp_size = max(1, args.dp // args.nnodes)
    # Cache fetch and beam groups need the full capacity.
    requires_global_capacity = args.enable_dp_prompt_cache_fetch or args.diverse_mode
    if local_dp_size > 1 and not requires_global_capacity and is_hybrid_att_model(args.model_dir):
        return (args.running_max_req_size + local_dp_size - 1) // local_dp_size
    return args.running_max_req_size


def _derive_max_req_total_len_from_model_config(model_dir: str) -> Optional[int]:
    """
    Derive `max_req_total_len` from model config.json.

    Keep the derivation aligned with LightLLM's RoPE initialization logic:
    - If `max_sequence_length` exists: use it directly.
    - Otherwise: use `max_position_embeddings * rope_scaling.factor` (factor defaults to 1.0).
    """

    try:
        cfg = get_config_json(model_dir)
    except Exception as e:
        logger.warning(f"failed to load config.json for max_req_total_len derive: {e}")
        return None

    candidates = [cfg]

    llm_cfg = cfg.get("llm_config")
    if isinstance(llm_cfg, dict):
        candidates.append(llm_cfg)

    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict):
        candidates.append(text_cfg)

    thinker_cfg = cfg.get("thinker_config")
    if isinstance(thinker_cfg, dict):
        thinker_text_cfg = thinker_cfg.get("text_config")
        if isinstance(thinker_text_cfg, dict):
            candidates.append(thinker_text_cfg)

    def _find_key(key: str):
        for c in candidates:
            if isinstance(c, dict) and key in c and c[key] is not None:
                return c.get(key)
        return None

    def _find_rope_scaling() -> dict:
        rope_scaling = _find_key("rope_scaling")
        if rope_scaling is None:
            return {}
        if isinstance(rope_scaling, dict):
            return rope_scaling
        return {}

    max_sequence_length = _find_key("max_sequence_length")
    if max_sequence_length is not None:
        try:
            val = int(max_sequence_length)
            if val > 0:
                return val
        except Exception:
            return None

    max_position_embeddings = _find_key("max_position_embeddings")
    if max_position_embeddings is None:
        return None

    rope_scaling = _find_rope_scaling()
    rope_type = None
    for k in ("rope_type", "type", "__type"):
        v = rope_scaling.get(k)
        if isinstance(v, str) and v.strip():
            rope_type = v.strip().lower()
            break

    # Align with `lightllm/models/llama/model.py` RoPE initialization:
    # - `yarn/dynamic/su/llama3`: do NOT multiply by `rope_scaling.factor` for max length.
    # - `default/mrope` (and unknown): multiply by factor when present.
    no_factor_types = {"yarn", "dynamic", "su", "llama3"}
    multiply_factor = True
    if rope_type is not None and rope_type in no_factor_types:
        multiply_factor = False

    try:
        factor_raw = rope_scaling.get("factor", 1.0)
        factor = 1.0 if factor_raw is None else float(factor_raw)
    except Exception:
        factor = 1.0

    try:
        max_pos = float(max_position_embeddings)
        val = int(max_pos * factor) if multiply_factor else int(max_pos)
        if val > 0:
            logger.info(
                "auto set max_req_total_len=%s (rope_type=%s,max_position_embeddings=%s,factor=%s, multiply_factor=%s)",
                val,
                rope_type,
                max_position_embeddings,
                factor,
                multiply_factor,
            )
            return val
    except Exception:
        return None

    return None


def auto_set_max_req_total_len(args) -> None:
    """
    Ensure `args.max_req_total_len` is an int.

    If the user provides a value, keep it.
    If it's None, auto-derive from config.json; fallback to 16384.
    """

    default_fallback = 16384
    if args.max_req_total_len is not None:
        return

    model_dir = args.model_dir
    if not model_dir:
        logger.warning("model_dir is empty; fallback max_req_total_len=16384")
        args.max_req_total_len = default_fallback
        return

    try:
        derived = _derive_max_req_total_len_from_model_config(model_dir)
    except Exception as e:
        logger.warning(f"failed to derive max_req_total_len from model config: {e}")
        derived = None

    if derived is None:
        logger.warning(f"cannot derive max_req_total_len from model config; fallback to {default_fallback}")
        args.max_req_total_len = default_fallback
        return

    args.max_req_total_len = int(derived)
    logger.info(f"auto derived max_req_total_len={args.max_req_total_len} from model config")


def auto_set_fused_shared_experts(args) -> None:
    """
    Route fused shared experts to supported model families and write the final
    decision to `args.enable_fused_shared_experts`.
    """

    if args.enable_fused_shared_experts:
        logger.info("skip auto setting fused shared experts: already enabled")
        return

    if args.enable_ep_moe:
        logger.info("do not enable fused shared experts: EP MoE uses a separate implementation")
        return

    model_dir = args.model_dir
    if not model_dir:
        logger.info("do not enable fused shared experts: model_dir is empty")
        return

    model_type = get_model_type(model_dir)
    supported_model_types = {
        "deepseek_v3",
        "deepseek_v31",
        "deepseek_v32",
        "deepseek_v4",
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_moe",
        "qwen4_exp",
        "qwen4_moe_text",
        "qwen4_exp_text",
    }
    if model_type not in supported_model_types:
        logger.info(f"do not enable fused shared experts: unsupported model_type={model_type}")
        return

    args.enable_fused_shared_experts = True
    logger.info(f"auto enable fused shared experts for model_type={model_type}")


def _get_config_llm_keyvalue(model_path: str, key_name: list[str]):
    config_json = get_config_json(model_path)
    for key in key_name:
        value = config_json.get(key)
        if value is None:
            llm_config = config_json.get("llm_config")
            if isinstance(llm_config, dict):
                value = llm_config.get(key)
        if value is None:
            text_config = config_json.get("text_config")
            if isinstance(text_config, dict):
                value = text_config.get(key)
        thinker_config = config_json.get("thinker_config")
        if isinstance(thinker_config, dict):
            thinker_text_config = thinker_config.get("text_config")
            if isinstance(thinker_text_config, dict) and thinker_text_config.get(key) is not None:
                value = thinker_text_config.get(key)
        if value is not None:
            return value

    logger.error(f"cannot get {key_name} from config.json, return None")

    return None


def get_hidden_size(model_path: str) -> Optional[int]:
    hidden_size = _get_config_llm_keyvalue(model_path=model_path, key_name=["hidden_size", "n_embd", "n_embed"])
    if isinstance(hidden_size, int):
        return hidden_size
    return None


def get_eos_token_ids(model_path: str) -> Optional[List[int]]:
    # Gemma4 and Qwen4 publish their stop IDs in generation_config.json.
    if get_model_type(model_path) in ("gemma4", "qwen4_moe", "qwen4_exp", "qwen4_moe_text", "qwen4_exp_text"):
        try:
            generation_config_path = os.path.join(model_path, "generation_config.json")
            with open(generation_config_path, "r") as file:
                eos_token_id = json.load(file).get("eos_token_id")
            if isinstance(eos_token_id, int):
                return [eos_token_id]
            if isinstance(eos_token_id, list):
                return eos_token_id
        except Exception:
            pass

    try:
        # qwen3-omini special eos_token_id
        config_json = get_config_json(model_path)
        assert config_json["architectures"][0] == "Qwen3OmniMoeForConditionalGeneration"
        return [151645]
    except:
        pass

    # Qwen3.5 checkpoints can have an eos_token_id in config that differs from
    # tokenizer.eos_token_id. In practice tokenizer.eos_token_id is the reliable
    # stop id (<|im_end|>, <|endoftext|>) for detokenization/stop behavior.
    try:
        config_json = get_config_json(model_path)
        model_type = config_json.get("model_type") or config_json.get("text_config", {}).get("model_type")
        if model_type in {"qwen3_5", "sensenova_loop", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"}:
            from transformers import AutoTokenizer

            eos_token_ids = []

            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
            if tokenizer.eos_token_id is not None:
                eos_token_ids.append(int(tokenizer.eos_token_id))

            generation_config_path = os.path.join(model_path, "generation_config.json")
            if os.path.exists(generation_config_path):
                with open(generation_config_path, "r") as file:
                    generation_eos_token_id = json.load(file).get("eos_token_id")
                if isinstance(generation_eos_token_id, int):
                    eos_token_ids.append(generation_eos_token_id)
                elif isinstance(generation_eos_token_id, list):
                    eos_token_ids.extend(generation_eos_token_id)

            config_eos_token_id = _get_config_llm_keyvalue(model_path=model_path, key_name=["eos_token_id"])
            if isinstance(config_eos_token_id, int):
                eos_token_ids.append(config_eos_token_id)
            elif isinstance(config_eos_token_id, list):
                eos_token_ids.extend(config_eos_token_id)

            if eos_token_ids:
                return list(set(eos_token_ids))
    except Exception:
        pass

    eos_token_id = _get_config_llm_keyvalue(model_path=model_path, key_name=["eos_token_id"])
    if isinstance(eos_token_id, int):
        return [eos_token_id]
    if isinstance(eos_token_id, list):
        return eos_token_id

    assert False, "error eos_token_id format in config.json"
    return


def get_token_id(token: str) -> int:
    from lightllm.server.build_prompt import tokenizer

    return int(tokenizer.convert_tokens_to_ids(token))


def get_model_architectures(model_path: str):
    try:
        config_json = get_config_json(model_path)
        arch = config_json["architectures"][0]
        return arch
    except:
        logger.error("can not get architectures from config.json, return unknown_architecture")
        return "unknown_architecture"


def get_vocab_size(model_path: str):
    try:
        config_json = get_config_json(model_path)
        # qwen3-omini special
        thinker_config = config_json.get("thinker_config")
        if isinstance(thinker_config, dict):
            for sub_key in ("llm_config", "text_config"):
                sub_cfg = thinker_config.get(sub_key)
                if isinstance(sub_cfg, dict) and sub_cfg.get("vocab_size") is not None:
                    return int(sub_cfg["vocab_size"])
            if thinker_config.get("vocab_size") is not None:
                return int(thinker_config["vocab_size"])
        for sub_key in ("llm_config", "text_config"):
            sub_cfg = config_json.get(sub_key)
            if isinstance(sub_cfg, dict) and sub_cfg.get("vocab_size") is not None:
                return int(sub_cfg["vocab_size"])
        vocab_size = config_json["vocab_size"]
        if not isinstance(vocab_size, int):
            vocab_size = int(vocab_size)
        return vocab_size
    except:
        logger.error("can not get vocab_size from config.json, return 0")
        return 0


def get_dtype(model_path: str):
    torch_dtype = _get_config_llm_keyvalue(model_path=model_path, key_name=["torch_dtype", "dtype", "model_dtype"])
    if torch_dtype is None:
        logger.warning("torch_dtype not in config.json, use float16 as default")
        return "float16"
    else:
        return torch_dtype


@lru_cache(maxsize=None)
def has_vision_module(model_path: str) -> bool:
    try:
        from transformers.configuration_utils import PretrainedConfig

        model_cfg, _ = PretrainedConfig.get_config_dict(model_path)
        model_type = model_cfg["model_type"]
        if model_type == "qwen":
            # QWenVisionTransformer
            model_cfg["visual"]
            return True
        elif model_type == "qwen2_vl":
            # Qwen2VisionTransformerPretrainedModel
            model_cfg["vision_config"]
            return True
        elif model_type == "qwen2_5_vl":
            # Qwen2_5_VisionTransformerPretrainedModel
            model_cfg["vision_config"]
            return True
        elif model_type in ["qwen3_vl", "qwen3_vl_moe", "glm5_next"]:
            # Qwen3VisionTransformerPretrainedModel
            model_cfg["vision_config"]
            return True
        elif model_type == "deepseek_v41":
            return (model_cfg.get("vision_config") or {}).get("num_hidden_layers", 0) > 0
        elif model_type == "deepseek_v4":
            return model_cfg.get("vision_n_layers", 0) > 0
        elif model_type == "internvl_chat":
            return True
        elif model_type == "gemma3":
            return True
        elif model_type == "gemma4":
            model_cfg["vision_config"]
            return model_cfg["vision_config"] is not None
        elif (
            model_cfg.get("thinker_config", {}).get("vision_config", {}).get("model_type")
            == "qwen3_omni_moe_vision_encoder"
        ):
            # Qwen3OmniMoeVisionTransformerPretrainedModel
            return True
        elif model_type == "neo_chat":
            return True
        elif model_type in ("qwen4_moe", "qwen4_exp"):
            return model_cfg.get("vision_config") is not None
        elif model_type in ["qwen3_5", "sensenova_loop", "qwen3_5_moe"]:
            return True
        else:
            raise Exception("unknown vision model type")
    except:
        logger.info(f"model path: {model_path} does not has vision module")
        return False


@lru_cache(maxsize=None)
def has_audio_module(model_path: str) -> bool:
    try:
        from transformers.configuration_utils import PretrainedConfig

        model_cfg, _ = PretrainedConfig.get_config_dict(model_path)
        if model_cfg.get("thinker_config") is not None:
            model_cfg = model_cfg["thinker_config"]
        audio_config = model_cfg["audio_config"]
        model_type = audio_config["model_type"]
        if model_type == "clap_audio_model" or model_type == "whisper":
            # WhisperAudioModel
            return True
        elif model_type == "qwen3_omni_moe_audio_encoder":
            # Qwen3OmniMoeAudioEncoder
            return True
        else:
            raise Exception("unknown audio model type")
    except:
        logger.info(f"model path: {model_path} does not has audio module")
        return False


@lru_cache(maxsize=None)
def is_linear_att_mixed_model(model_path: str) -> bool:
    try:
        from transformers.configuration_utils import PretrainedConfig

        model_cfg, _ = PretrainedConfig.get_config_dict(model_path)
        model_type = model_cfg["model_type"]
        return model_type in [
            "qwen3_next",
            "qwen3_5",
            "sensenova_loop",
            "qwen3_5_moe",
            "qwen3_5_text",
            "qwen3_5_moe_text",
            "qwen4_moe",
            "qwen4_exp",
            "qwen4_moe_text",
            "qwen4_exp_text",
            "glm5_next",
            "glm5_next_text",
        ]
    except:
        logger.info(f"model path: {model_path} does not has linear hybrid attention")
        return False


@lru_cache(maxsize=None)
def is_hybrid_att_model(model_path: str) -> bool:
    """Models whose non-full attention state follows hybrid checkpoint pages."""
    return get_model_type(model_path) in ("deepseek_v4", "deepseek_v41") or is_linear_att_mixed_model(model_path)


def get_model_type(model_path: str) -> Optional[str]:
    """Get model type from config.json"""
    try:
        config_json = get_config_json(model_path)
        model_type = config_json.get("model_type")
        if not model_type:
            text_config = config_json.get("text_config")
            if isinstance(text_config, dict):
                model_type = text_config.get("model_type")
        return model_type
    except Exception as e:
        logger.error(f"Failed to get model_type from {model_path}: {e}")
        return None


def get_default_disable_chunked_mm_input(model_path: str) -> bool:
    return get_model_type(model_path) in ("neo_chat", "deepseek_v4", "gemma4")


@lru_cache(maxsize=None)
def get_model_type_v1() -> Optional[str]:
    start_args = get_env_start_args()
    return get_model_type(start_args.model_dir)


def get_tool_call_parser_for_model(model_path: str) -> Optional[str]:
    """Auto-detect tool_call_parser based on model type"""
    model_type = get_model_type(model_path)
    if model_type is None:
        return None

    # Qwen3.5 and Qwen4 series
    if model_type in [
        "qwen3_5",
        "sensenova_loop",
        "qwen3_5_moe",
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "qwen4_moe",
        "qwen4_exp",
        "qwen4_moe_text",
        "qwen4_exp_text",
    ]:
        return "qwen3_coder"

    # Qwen3 series
    if model_type in [
        "qwen3",
        "qwen3_moe",
        "qwen3_omni_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_vl_text",
        "qwen3_vl_moe_text",
    ]:
        return "qwen25"

    # DeepSeek V3
    if model_type == "deepseek_v3":
        return "deepseekv3"

    # DeepSeek V3.1
    if model_type == "deepseek_v31":
        return "deepseekv31"

    # DeepSeek V32
    if model_type == "deepseek_v32":
        return "deepseekv32"

    # DeepSeek V4
    if model_type == "deepseek_v41":
        return "deepseekv41"
    if model_type == "deepseek_v4":
        return "deepseekv4"

    return None


def get_reasoning_parser_for_model(model_path: str) -> Optional[str]:
    """Auto-detect reasoning_parser based on model type"""
    model_type = get_model_type(model_path)
    if model_type is None:
        return None

    # Qwen3, Qwen3.5 and Qwen4 series
    if model_type in [
        "qwen3",
        "qwen3_moe",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_vl_text",
        "qwen3_vl_moe_text",
        "qwen3_omni_moe",
        "qwen3_5",
        "sensenova_loop",
        "qwen3_5_moe",
        "qwen3_5_text",
        "qwen3_5_moe_text",
        "qwen4_moe",
        "qwen4_exp",
        "qwen4_moe_text",
        "qwen4_exp_text",
    ]:
        return "qwen3"

    # DeepSeek V4
    if model_type in ("deepseek_v4", "deepseek_v41"):
        return "deepseek-v4"

    # DeepSeek V3
    if model_type in ["deepseek_v3", "deepseek_v31", "deepseek_v32"]:
        return "deepseek-v3"

    # DeepSeek R1
    if model_type == "deepseek_r1":
        return "deepseek-r1"

    # Gemma-4 (all variants share the same Harmony-like <|channel>...<channel|> format)
    if model_type == "gemma4":
        return "gemma4"

    return None


def auto_set_response_parsers(args) -> None:
    """Infer response parsers from model config unless explicitly configured."""
    if args.tool_call_parser is None:
        args.tool_call_parser = get_tool_call_parser_for_model(args.model_dir)
        if args.tool_call_parser:
            logger.info(f"Auto set tool_call_parser to {args.tool_call_parser} based on model type")

    if args.reasoning_parser is None:
        args.reasoning_parser = get_reasoning_parser_for_model(args.model_dir)
        if args.reasoning_parser:
            logger.info(f"Auto set reasoning_parser to {args.reasoning_parser} based on model type")


@lru_cache(maxsize=None)
def ffn_use_tanh_approximate_gelu() -> bool:
    try:
        start_args = get_env_start_args()
        model_type = get_model_type(start_args.model_dir)
        if model_type in ["gemma4"]:
            logger.info("Gemma4 uses tanh-approximate-gelu for FFN")
            return True
    except:
        pass

    return False
