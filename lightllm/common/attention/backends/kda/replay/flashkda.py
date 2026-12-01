"""KDA replay prefill that always runs FlashKDA. The forward is the replay Triton prefill."""

from .. import KDAAttConfig
from ..utils import _check_flashkda
from .triton import ReplayKDAPrefillBackend


class ReplayFlashKDAPrefillBackend(ReplayKDAPrefillBackend):
    """Explicit FlashKDA prefill over replay state."""

    name = "replay_flashkda_prefill"
    phase = "prefill"
    use_ssm_replay = True

    @classmethod
    def _check_supported(cls, att_config: KDAAttConfig) -> None:
        _check_flashkda(cls, att_config)
