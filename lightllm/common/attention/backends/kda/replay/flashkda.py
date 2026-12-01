"""KDA FlashKDA prefill over replay state."""

from ..native.flashkda import FlashKDAPrefillBackend


class ReplayFlashKDAPrefillBackend(FlashKDAPrefillBackend):
    """Prefill over replay state. It uses the native FlashKDA forward."""

    # --- 属性 ---
    @property
    def name(self) -> str:
        return "replay_flashkda_prefill"

    @property
    def phase(self) -> str:
        return "prefill"

    use_ssm_replay = True
