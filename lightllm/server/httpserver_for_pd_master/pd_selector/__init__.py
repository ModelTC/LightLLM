from .pd_selector import (
    PDSelector,
    RandomSelector,
    RoundRobinSelector,
    AdaptiveLoadSelector,
    LoadBalancedCacheAwareSelector,
    PDSelectionExtraInfo,
)
from .decode_balancer import DualPathDecodeBalancer, DualPathDecodeConfig
from .tiered_dualpath import (
    LengthTieredCacheAwareConfig,
    LengthTieredCacheAwarePolicy,
    TieredDualPathSelector,
)


def create_selector(selector_type: str, pd_manager) -> PDSelector:
    if selector_type == "random":
        return RandomSelector(pd_manager)
    elif selector_type == "round_robin":
        return RoundRobinSelector(pd_manager)
    elif selector_type == "adaptive_load":
        return AdaptiveLoadSelector(pd_manager)
    elif selector_type == "cache_aware":
        return LoadBalancedCacheAwareSelector(pd_manager)
    elif selector_type == "tiered_dualpath":
        return TieredDualPathSelector(pd_manager)
    else:
        raise ValueError(f"Invalid selector type: {selector_type}")
