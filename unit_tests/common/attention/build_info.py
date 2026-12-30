"""Values already fixed when a test constructs an attention backend directly."""

from types import SimpleNamespace

from lightllm.common.attention.backend.backend import AttentionBackend, AttentionBuildInfo
from lightllm.common.attention.backend.backends.gqa.gqa_noquant import GQAAttConfig
from lightllm.common.attention.backend.backends.gqa.gqa_fp8kv import FP8KVAttConfig
from lightllm.common.attention.backend.backends.gqa.gqa_intxkv import IntXKVAttConfig


def build_info(
    *,
    page_size: int = 1,
    max_seq_len: int = 512,
    graph_max_batch_size: int = 8,
    diverse_mode: bool = False,
    max_decode_rows: int | None = None,
    graph_max_kv_seq_len: int | None = None,
    max_decode_rows_per_request: int = 1,
    dynamic_verify: bool = False,
) -> AttentionBuildInfo:
    return AttentionBuildInfo(
        page_size=page_size,
        max_seq_len=max_seq_len,
        graph_max_batch_size=graph_max_batch_size,
        diverse_mode=diverse_mode,
        max_decode_rows=graph_max_batch_size if max_decode_rows is None else max_decode_rows,
        graph_max_kv_seq_len=graph_max_kv_seq_len,
        max_decode_rows_per_request=max_decode_rows_per_request,
        dynamic_verify=dynamic_verify,
    )


def gqa_att(**fields):
    """普通 GQA、分组 int8/int4 或 FP8 的配置。kv_quant 决定类型。"""
    kv_quant = fields.pop("kv_quant", None)
    group_size = fields.pop("kv_quant_group_size", None)
    has_q_scale = fields.pop("has_q_scale", False)
    if kv_quant is None:
        if group_size is not None:
            raise ValueError("kv_quant_group_size must be given exactly for the int8/int4 group kinds")
        return GQAAttConfig(**fields)
    if kv_quant in ("int8_group", "int4_group"):
        return IntXKVAttConfig(kv_quant=kv_quant, kv_quant_group_size=group_size, **fields)
    if kv_quant in ("fp8_per_head", "fp8_per_tensor"):
        if group_size is not None:
            raise ValueError("kv_quant_group_size must be given exactly for the int8/int4 group kinds")
        return FP8KVAttConfig(kv_quant=kv_quant, has_q_scale=has_q_scale, **fields)
    raise ValueError(
        "kv_quant must be one of ('int8_group', 'int4_group', 'fp8_per_head', 'fp8_per_tensor'), " f"got {kv_quant!r}"
    )


def select_backend(
    att_config,
    phase: str,
    backend_name: str,
    *,
    build_info: AttentionBuildInfo,
    microbatch_index: int = 0,
    role: str = "main",
    mtp_step: int = 0,
    enable_ep_moe: bool = False,
    hardware_platform: str = "cuda",
) -> AttentionBackend:
    """Select the way a model does: one FAMILY.PHASE entry on BackendSelector."""
    from lightllm.common.attention.backend import selector

    registered = selector.get_platform_registry(platform_name=hardware_platform).get(type(att_config))
    att_backend = {}
    if registered is not None and backend_name != "auto":
        att_backend[f"{registered.name}.{phase}"] = backend_name
    args = SimpleNamespace(
        att_backend=att_backend,
        mtp_step=mtp_step,
        enable_ep_moe=enable_ep_moe,
        hardware_platform=hardware_platform,
    )
    return selector.BackendSelector(args, build_info=build_info, role=role).select(
        att_config,
        phase,
        microbatch_index=microbatch_index,
    )
