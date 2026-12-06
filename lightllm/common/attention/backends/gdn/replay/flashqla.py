"""GDN replay prefill with FlashQLA. The chunk kernel is the native FlashQLA prefill."""

from ..native.flashqla import FlashQLAGDNPrefillBackend


class ReplayFlashQLAGDNPrefillBackend(FlashQLAGDNPrefillBackend):
    """Prefill over replay state. The computation is the native FlashQLA prefill."""

    # --- 属性 ---

    use_ssm_replay = True
