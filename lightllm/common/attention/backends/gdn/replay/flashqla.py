"""GDN replay prefill with FlashQLA. The chunk kernel is the native FlashQLA prefill."""

from ..native.flashqla import FlashQLAGDNPrefillBackend


class ReplayFlashQLAGDNPrefillBackend(FlashQLAGDNPrefillBackend):
    """Prefill over replay state. The computation is the native FlashQLA prefill."""

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "replay_flashqla_gdn_prefill"

    @property
    def phase(self) -> str:
        return "prefill"

    use_ssm_replay = True
