"""GDN prefill with the FlashQLA chunk kernel; decode uses the Triton implementations."""

from .triton import TritonGDNPrefillBackend


class FlashQLAGDNPrefillBackend(TritonGDNPrefillBackend):
    name = "flashqla_gdn_prefill"
    phase = "prefill"

    @classmethod
    def check_runtime_available(cls, att_config) -> None:
        from lightllm.utils.backend_validator import (
            _validate_flashqla,
            raise_unless_available,
        )

        raise_unless_available(*_validate_flashqla())

    @staticmethod
    def load_chunk_kernel():
        from flash_qla import chunk_gated_delta_rule

        return chunk_gated_delta_rule
