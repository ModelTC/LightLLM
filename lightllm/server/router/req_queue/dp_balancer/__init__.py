from .roundrobin import RoundRobinDpBalancer
from typing import List
from lightllm.server.router.req_queue.base_queue import BaseQueue
from .bs import DpBsBalancer
from .cache_aware import DpCacheAwareBalancer
from .dualpath import DpDualPathBalancer, DpDualPathConfig, DpTieredCacheAwareBalancer


def get_dp_balancer(args, dp_size_in_node: int, inner_queues: List[BaseQueue]):
    if args.dp_balancer == "round_robin":
        return RoundRobinDpBalancer(dp_size_in_node, inner_queues)
    elif args.dp_balancer == "bs_balancer":
        return DpBsBalancer(dp_size_in_node, inner_queues)
    elif args.dp_balancer == "cache_aware":
        if args.disable_dynamic_prompt_cache:
            raise ValueError("cache_aware DP balancing requires dynamic prompt cache")
        return DpCacheAwareBalancer(dp_size_in_node, inner_queues, run_mode=args.run_mode, args=args)
    elif args.dp_balancer == "dualpath":
        return DpDualPathBalancer(
            dp_size_in_node, inner_queues, config=DpDualPathConfig.from_env(default_mode="dualpath")
        )
    elif args.dp_balancer == "least_reqs":
        return DpDualPathBalancer(
            dp_size_in_node,
            inner_queues,
            config=DpDualPathConfig.from_env(default_mode="least_reqs", allow_mode_env_override=False),
        )
    elif args.dp_balancer == "tiered_cache_aware":
        if args.run_mode != "decode" and args.disable_dynamic_prompt_cache:
            raise ValueError("tiered_cache_aware DP balancing requires dynamic prompt cache")
        return DpTieredCacheAwareBalancer(dp_size_in_node, inner_queues, run_mode=args.run_mode, args=args)
    else:
        raise ValueError(f"Invalid dp balancer: {args.dp_balancer}")
