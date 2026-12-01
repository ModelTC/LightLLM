"""KDA prefill that always runs FlashKDA. It inherits the Triton prefill, including the shared forward."""

from .. import KDAAttConfig
from ..utils import _check_flashkda
from .triton import KDAPrefillBackend


class FlashKDAPrefillBackend(KDAPrefillBackend):
    """Explicit FlashKDA prefill over native state. auto continues to mix kernels in KDAPrefillBackend."""

    name = "flashkda_prefill"
    phase = "prefill"

    @classmethod
    def _check_supported(cls, att_config: KDAAttConfig) -> None:
        _check_flashkda(cls, att_config)
