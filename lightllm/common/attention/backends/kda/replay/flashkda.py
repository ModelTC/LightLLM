"""KDA FlashKDA prefill over replay state."""

from ..native.flashkda import FlashKDAPrefillBackend


class ReplayFlashKDAPrefillBackend(FlashKDAPrefillBackend):
    """Prefill over replay state. It uses the native FlashKDA forward."""

    name = "replay_flashkda_prefill"
    phase = "prefill"
    use_ssm_replay = True
