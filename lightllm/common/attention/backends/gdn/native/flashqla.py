"""GDN prefill with the FlashQLA chunk kernel; decode uses the Triton implementations."""

from lightllm.common.attention.backend import AttentionBuildInfo
from .triton import TritonGDNPrefillBackend


class FlashQLAGDNPrefillBackend(TritonGDNPrefillBackend):
    # --- 机器检查 ---
    @classmethod
    def check_runtime_available(cls, role: str, att_config, build_info: AttentionBuildInfo) -> None:
        from lightllm.utils.backend_validator import (
            _validate_flashqla,
            raise_unless_available,
        )

        raise_unless_available(*_validate_flashqla())
