"""Request-local cluster cache snapshot and cost-based placement for PD Master."""
import asyncio
import hmac
import os
import time
from dataclasses import dataclass, replace

from lightllm.common.kv_cache.cluster_l2 import ClusterConfig, MAX_KEYS
from lightllm.utils.kv_cache_utils import compute_token_list_hash
from .pd_selector import PDSelectionExtraInfo


@dataclass
class ClusterMatch:
    local: tuple
    keys: list
    locations: dict
    elapsed_ms: float


class ClusterRouter:
    def __init__(self, config: ClusterConfig):
        self.config = replace(config, timeout=0.025)
        self.page = int(os.getenv("LIGHTLLM_CLUSTER_L2_PAGE_TOKENS", "8192"))
        self.tail = int(os.getenv("LIGHTLLM_CLUSTER_L2_TAIL", "2541"))
        self.compute_tps = float(os.getenv("LIGHTLLM_CLUSTER_L2_PREFILL_TPS", "150000"))
        self.remote_bps = float(os.getenv("LIGHTLLM_CLUSTER_L2_RDMA_GBPS", "10")) * 1e9
        self.local_bps = float(os.getenv("LIGHTLLM_CLUSTER_L2_LOCAL_GBPS", "24")) * 1e9
        self.min_tokens = int(os.getenv("LIGHTLLM_HOST_PREFIX_L2_MIN_TOKENS", "16384"))
        if min(self.page, self.remote_bps, self.local_bps, self.compute_tps) <= 0 or self.tail < 1:
            raise ValueError("Invalid cluster routing geometry or transfer rate")
        self.capacity = asyncio.Semaphore(8)

    def _keys(self, ids):
        count = min(MAX_KEYS, max(0, len(ids) - self.tail) // self.page)
        return [
            (h, (i + 1) * self.page)
            for i, h in enumerate(compute_token_list_hash(ids[: count * self.page + 1], self.page))
        ]

    async def lookup(self, ids, headers, local):
        """Return placement data and whether every peer ruled out a remote restore."""
        session = headers.get("X-Session-Id", "")
        ended = headers.get("X-Agent-Event", "") == "end"
        if self.capacity.locked() or (not session and len(ids) < self.min_tokens):
            return local, False
        start = time.monotonic()
        lease = None
        if session:
            branch = headers.get("X-Agent-Branch", "main")
            digest = hmac.digest(self.config.secret, (session + "\0" + branch).encode(), "sha256").hex()
            lease = [digest, time.time_ns(), ended]
        async with self.capacity:
            keys = await asyncio.to_thread(self._keys, ids) if len(ids) >= self.min_tokens else []

            async def probe(host):
                try:
                    return await asyncio.to_thread(self.config.probe, host, keys, lease)
                except (OSError, EOFError, ValueError, KeyError):
                    return None

            results = await asyncio.gather(*(probe(h) for h in self.config.nodes))
        locations = {host: r for host, r in zip(self.config.nodes, results) if r and len(r["ready"]) == len(keys)}
        if not any(any(r["ready"]) for r in locations.values()):
            # Missing replies and truncated probes leave the worker free to retry.
            complete = len(locations) == len(self.config.nodes) and len(keys) == (len(ids) - self.tail) // self.page
            return local, bool(keys) and complete
        return ClusterMatch(local, keys, locations, (time.monotonic() - start) * 1000), False

    def select(self, snapshot, workers, policy, chars, tokens):
        match, rpc_ms, _ = snapshot.local

        def estimate(worker):
            host = worker.client_ip_port.split(":")[0]
            queue = worker.dispatched_prompt_chars * tokens / max(1, chars) / self.compute_tps
            prior = policy._find_worker_match_info(match, worker)
            hbm = 0
            if (
                prior
                and prior[1] is not None
                and (
                    not policy.config.owner_stale_ttl_s
                    or time.monotonic() - prior[1] <= policy.config.owner_stale_ttl_s
                )
            ):
                hbm = min(max(0, tokens - self.tail), int(prior[0] * tokens / max(1, chars)))
            hit, transfer = hbm, 0.0
            here = snapshot.locations.get(host)
            if here:
                for i, (_, end) in enumerate(snapshot.keys):
                    if end <= hbm:
                        continue
                    page_cost = here["page_bytes"] / self.local_bps
                    if not here["ready"][i]:
                        peers = [
                            r for r in snapshot.locations.values() if r["layout"] == here["layout"] and r["ready"][i]
                        ]
                        if not peers:
                            break
                        page_cost += here["page_bytes"] / self.remote_bps * (2 if all(r["busy"] for r in peers) else 1)
                    if page_cost >= (end - hit) / self.compute_tps:
                        break
                    transfer += page_cost
                    hit = end
            work = (tokens - hit) / self.compute_tps + transfer
            return queue + work, worker.dispatched_req_num, -hit, work

        best = min(workers, key=estimate)
        _, _, neg_hit, work = estimate(best)
        return best, PDSelectionExtraInfo(
            estimated_cache_hit_rate=-neg_hit / tokens,
            effective_prefill_load_chars=max(1, round(chars * work * self.compute_tps / tokens)),
            cache_rpc_ms=rpc_ms + snapshot.elapsed_ms,
        )
