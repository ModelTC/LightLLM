"""Drain a resident DP group before changing roles over its registered PD connection."""
import asyncio
import logging
import os
import time
from lightllm.server.pd_io_struct import ObjType
from lightllm.utils.pd_wire_codec import pd_wire_dumps

logger = logging.getLogger(__name__)


class ElasticController:
    def __init__(self, manager):
        self.manager = manager
        self.cooldown = float(os.getenv("LIGHTLLM_PD_ROLE_COOLDOWN_S", "60"))
        self.drain = float(os.getenv("LIGHTLLM_PD_ROLE_DRAIN_S", "90"))
        self.p_capacity = float(os.getenv("LIGHTLLM_PD_P_QUEUE_CHARS", "300000"))
        self.d_capacity = float(os.getenv("LIGHTLLM_PD_D_QUEUE_REQS", "64"))
        self.last_change = time.monotonic()
        self.candidate = None
        self.samples = 0
        if min(self.cooldown, self.drain, self.p_capacity, self.d_capacity) <= 0:
            raise ValueError("PD role limits must be positive")

    def choose(self, now):
        m = self.manager
        if not m.prefill_nodes or not m.decode_nodes or now - self.last_change < self.cooldown:
            return None
        p = sum(n.dispatched_prompt_chars for n in m.prefill_nodes) / self.p_capacity / len(m.prefill_nodes)
        d = sum(
            max(n.run_status.total_token_usage_rate, getattr(n, "role_claims", 0) / self.d_capacity)
            for n in m.decode_nodes
        ) / len(m.decode_nodes)
        donor = m.prefill_nodes if d > p else m.decode_nodes
        movable = [n for n in donor if n.start_args.get("pd_swing") and len(n.sub_connections) == 1]
        if len({n.client_ip_port for n in donor}) < 2 or not movable or max(p, d) < 0.65 or max(p, d) < 1.5 * min(p, d):
            self.candidate, self.samples = None, 0
            return None
        n = min(movable, key=lambda n: getattr(n, "role_claims", 0))
        self.samples = self.samples + 1 if self.candidate is n else 1
        self.candidate = n
        return n if self.samples >= 3 else None

    async def move(self, node):
        m = self.manager
        target = "decode" if node.mode == "prefill" else "prefill"
        async with m.selector.selection_lock:
            if m.url_to_pd_nodes.get(node.connection_key) is not node:
                return
            node.draining = True
            m.selector.update_nodes(m.prefill_nodes, m.decode_nodes)
        self.last_change = time.monotonic()
        self.candidate, self.samples = None, 0
        sent = False
        try:
            while getattr(node, "role_claims", 0):
                if time.monotonic() - self.last_change > self.drain:
                    return
                await asyncio.sleep(0.1)
            if m.url_to_pd_nodes.get(node.connection_key) is not node or len(node.sub_connections) != 1:
                return
            if not m.selector.prefill_nodes or not m.selector.decode_nodes:
                return
            ws = node.pick_websocket()
            epoch = int(node.start_args["pd_role_epoch"]) + 1
            logger.info("Drained %s for %s epoch %d", node.client_ip_port, target, epoch)
            # A lost reply is ambiguous. Never reuse this socket after sending the command.
            sent = True
            try:
                await asyncio.wait_for(ws.send_bytes(pd_wire_dumps((ObjType.PD_SWITCH_ROLE, target, epoch))), 3)
                for _ in range(150):
                    if m.url_to_pd_nodes.get(node.connection_key) is not node:
                        return
                    await asyncio.sleep(0.1)
            finally:
                if m.url_to_pd_nodes.get(node.connection_key) is node:
                    await asyncio.wait_for(ws.close(), 3)
        finally:
            if not sent:
                node.draining = False
                m.selector.update_nodes(m.prefill_nodes, m.decode_nodes)
            self.last_change = time.monotonic()

    async def run(self):
        while True:
            await asyncio.sleep(1)
            try:
                m = self.manager
                if m.prefill_nodes:
                    await m.selector.pd_node_stats.update_dispatched_info(p_nodes=m.prefill_nodes)
                node = self.choose(time.monotonic())
                if node is not None:
                    await self.move(node)
            except Exception:
                logger.exception("PD role transition failed")
