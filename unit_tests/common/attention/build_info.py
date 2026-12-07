"""Values already fixed when a test constructs an attention backend directly."""

from types import SimpleNamespace

from lightllm.common.attention.backend import AttentionBackend, AttentionBuildInfo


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
) -> AttentionBackend:
    """Select the way a model does: one FAMILY.PHASE entry on BackendSelector."""
    from lightllm.common.attention import selector

    registered = selector._REGISTRY.get(type(att_config))
    att_backend = {}
    if registered is not None and backend_name != "auto":
        att_backend[f"{registered.name}.{phase}"] = backend_name
    args = SimpleNamespace(att_backend=att_backend, mtp_step=mtp_step, enable_ep_moe=enable_ep_moe)
    return selector.BackendSelector(args, build_info=build_info, role=role).select(
        att_config,
        phase,
        microbatch_index=microbatch_index,
    )
