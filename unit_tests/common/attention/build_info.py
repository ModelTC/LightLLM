"""Values already fixed when a test constructs an attention backend directly."""

from lightllm.common.attention.backend import AttentionBuildInfo


def build_info(
    *,
    page_size: int = 1,
    max_seq_len: int = 512,
    graph_max_batch_size: int = 8,
    diverse_mode: bool = False,
    max_decode_rows: int | None = None,
) -> AttentionBuildInfo:
    return AttentionBuildInfo(
        page_size=page_size,
        max_seq_len=max_seq_len,
        graph_max_batch_size=graph_max_batch_size,
        diverse_mode=diverse_mode,
        max_decode_rows=graph_max_batch_size if max_decode_rows is None else max_decode_rows,
    )
