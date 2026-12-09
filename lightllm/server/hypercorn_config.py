"""Default Hypercorn settings for LightLLM HTTP servers."""

import os

from lightllm.utils.pd_wire_codec import get_pd_wire_max_frame_bytes

keep_alive_timeout = max(
    1,
    int(
        os.getenv(
            "LIGHTLLM_HYPERCORN_KEEP_ALIVE_TIMEOUT",
            os.getenv("LIGHTLLM_PD_MASTER_HTTP_KEEP_ALIVE_TIMEOUT", "300"),
        )
    ),
)
websocket_max_message_size = get_pd_wire_max_frame_bytes()
accesslog = None
