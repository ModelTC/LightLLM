"""Cross-node HostPrefixL2. Only metadata travels on the control connection.

One exporter per DP node serves the node-shared index. READs target a bounded
registered snapshot, never a reusable live slab address. A reader must receive
the final acknowledgement *after* local DMA completion before publishing any
bytes. A disconnected or timed-out reader can therefore never commit a torn
page, even when its export window is immediately recycled.
"""
from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import socketserver
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)
Key = tuple[int, int]
MAX_KEYS = 128
MAX_FRAME = 1 << 20


@dataclass(frozen=True)
class ClusterConfig:
    nodes: tuple[str, ...]
    namespace: str
    secret: bytes = field(repr=False)
    port: int = 18579
    timeout: float = 1.0
    batch: int = 4

    @classmethod
    def from_env(cls):
        nodes = tuple(
            dict.fromkeys(n.strip() for n in os.getenv("LIGHTLLM_CLUSTER_L2_NODES", "").split(",") if n.strip())
        )
        if not nodes:
            return None
        secret = Path(os.environ["LIGHTLLM_CLUSTER_L2_KEY_FILE"]).read_bytes().strip()
        ns = os.environ["LIGHTLLM_CLUSTER_L2_NAMESPACE"].strip()
        if len(secret) < 32 or not ns:
            raise ValueError("Cluster L2 requires a unique checkpoint namespace and >=32-byte secret")
        return cls(nodes, ns, secret, int(os.getenv("LIGHTLLM_CLUSTER_L2_PORT", "18579")))

    def send(self, sock, message):
        data = json.dumps(message, separators=(",", ":")).encode()
        if len(data) > MAX_FRAME:
            raise ValueError("Oversize L2 frame")
        sock.sendall(struct.pack("!I", len(data)) + hmac.digest(self.secret, data, "sha256") + data)

    def recv(self, sock):
        def exact(n):
            buf = bytearray()
            while len(buf) < n:
                part = sock.recv(n - len(buf))
                if not part:
                    raise EOFError("Incomplete cluster L2 frame")
                buf.extend(part)
            return bytes(buf)

        (size,) = struct.unpack("!I", exact(4))
        if size > MAX_FRAME:
            raise ValueError("Oversize L2 frame")
        mac, data = exact(32), exact(size)
        if not hmac.compare_digest(mac, hmac.digest(self.secret, data, "sha256")):
            raise ValueError("Invalid L2 frame signature")
        return json.loads(data)

    @contextlib.contextmanager
    def request(self, host, op, keys, **kwargs):
        nonce = secrets.token_hex(16)
        with socket.create_connection((host, self.port), timeout=self.timeout) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send(sock, dict(ns=self.namespace, nonce=nonce, op=op, keys=keys, **kwargs))
            reply = self.recv(sock)
            if reply["nonce"] != nonce:
                raise ValueError("Unexpected L2 response")
            yield sock, reply

    def probe(self, host, keys, lease=None):
        with self.request(host, "probe", keys, lease=lease) as (_, reply):
            return reply


class NixlWindow:
    """Each reader owns one window and serializes reads on its IO thread."""

    def __init__(self, size):
        from nixl._api import nixl_agent, nixl_agent_config

        self.buffer = np.empty(size, dtype=np.uint8)
        self.address = self.buffer.ctypes.data
        self.name = "lightllm-l2-" + secrets.token_hex(12)
        self.agent = nixl_agent(self.name, nixl_agent_config(backends=["UCX"]))
        self.reg = self.agent.register_memory([(self.address, size, 0, "")], "DRAM")
        self.metadata = base64.b64encode(self.agent.get_agent_metadata()).decode()
        self.peers = {}

    def read(self, host, reply, size):
        name = reply["agent"]
        if self.peers.get(host) != name:
            if host in self.peers:
                self.agent.remove_remote_agent(self.peers.pop(host))
            resolved = self.agent.add_remote_agent(base64.b64decode(reply["meta"]))
            if isinstance(resolved, bytes):
                resolved = resolved.decode()
            if resolved != name:
                raise ValueError("Unexpected NIXL agent")
            self.peers[host] = name
        local = self.agent.get_xfer_descs([(self.address, size, 0)], "DRAM")
        remote = self.agent.get_xfer_descs([(reply["addr"], size, 0)], "DRAM")
        handle = self.agent.initialize_xfer("READ", local, remote, name)
        try:
            state = self.agent.transfer(handle)
            while state == "PROC":
                time.sleep(0.0001)
                state = self.agent.check_xfer_state(handle)
            if state != "DONE":
                raise IOError("NIXL READ failed")
        finally:
            self.agent.release_xfer_handle(handle)

    def close(self):
        for name in self.peers.values():
            self.agent.remove_remote_agent(name)
        self.agent.deregister_memory(self.reg)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(self.server.cluster.config.timeout)
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self.server.cluster.serve(self.request)
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            logger.debug("Cluster L2 request aborted", exc_info=True)


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    request_queue_size = 128
    daemon_threads = False

    def __init__(self, cluster):
        self.cluster = cluster
        self.capacity = threading.BoundedSemaphore(32)
        super().__init__((cluster.node, cluster.config.port), _Handler)

    def process_request(self, request, client_address):
        if not self.capacity.acquire(False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.capacity.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.capacity.release()


class ClusterL2:
    def __init__(self, store, config, node, leader, window_type=NixlWindow):
        if node not in config.nodes:
            raise ValueError("LIGHTLLM_CLUSTER_L2_NODE must be a member of LIGHTLLM_CLUSTER_L2_NODES")
        self.store, self.node, self.config = store, node, config
        self.layout = store.layout.fingerprint()
        self.size = store.page_bytes
        self.peers = [h for h in config.nodes if h != node]
        self._io = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="l2-read")
        self._probe = concurrent.futures.ThreadPoolExecutor(max(1, len(self.peers)), thread_name_prefix="l2-probe")
        self._export_lock = threading.Lock()
        self._reader = window_type(self.size * config.batch)
        self._server = None
        self.imported = self.exported = self.misses = self.failures = 0
        self.pending = {}
        self.leases = None
        if leader:
            self._export = window_type(self.size * config.batch)
            self._server = _Server(self)
            if getattr(store, "_shared_index", None) is not None:
                from lightllm.common.kv_cache.agent_retention import AgentRetention

                self.leases = AgentRetention(store._shared_index)
                self.leases.worker.start()
            threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True, name="l2-export").start()

    def serve(self, sock):
        cfg, store = self.config, self.store
        msg = cfg.recv(sock)
        if msg["ns"] != cfg.namespace or len(msg["keys"]) > MAX_KEYS:
            return
        keys = [tuple(k) for k in msg["keys"]]
        if any(
            len(k) != 2
            or not all(type(v) is int for v in k)
            or not 0 <= k[0] < 2**128
            or not 0 < k[1] < 2**32
            or k[1] % store.layout.page_tokens
            for k in keys
        ):
            return
        reply = dict(nonce=msg["nonce"], layout=self.layout, generation=store.generation)
        if msg["op"] == "probe":
            if self.leases and msg.get("lease"):
                branch, epoch, ended = msg["lease"]
                if isinstance(branch, str) and len(branch) == 64 and type(epoch) is int:
                    self.leases.observe(branch, epoch, [] if ended else keys)
            cfg.send(
                sock,
                dict(
                    **reply,
                    ready=[store.is_key_ready(k) for k in keys],
                    page_bytes=self.size,
                    busy=self._export_lock.locked(),
                    exported=self.exported,
                ),
            )
            return
        if msg["op"] != "read" or msg["layout"] != self.layout or not 0 < len(keys) <= cfg.batch:
            return
        with self._export_lock:
            pins = store.lookup_and_pin_prefix_ex(keys)
            try:
                if len(pins) != len(keys) or any(p[2] != msg["generation"] for p in pins):
                    cfg.send(sock, dict(**reply, ok=False))
                    return
                for i, (_, slot, _, _) in enumerate(pins):
                    self._export.buffer[i * self.size : (i + 1) * self.size] = store.slab[slot].numpy()
            finally:
                for _, slot, _, _ in pins:
                    store.unpin_read_slot(slot)
            ticket = secrets.token_hex(16)
            cfg.send(
                sock,
                dict(
                    **reply,
                    ok=True,
                    ticket=ticket,
                    agent=self._export.name,
                    addr=self._export.address,
                    meta=self._export.metadata,
                ),
            )
            if cfg.recv(sock) != {"read": ticket} or store.generation != msg["generation"]:
                return
            cfg.send(sock, {"commit": ticket})
            self.exported += len(keys)
            store.promote_prefix_keys(keys, generation=msg["generation"])

    def _read_pages(self, host, generation, keys, local_generation):
        cfg = self.config
        with cfg.request(host, "read", keys, layout=self.layout, generation=generation) as (sock, reply):
            if not reply["ok"] or reply["layout"] != self.layout or reply["generation"] != generation:
                return 0
            self._reader.read(host, reply, len(keys) * self.size)
            cfg.send(sock, {"read": reply["ticket"]})
            if cfg.recv(sock) != {"commit": reply["ticket"]}:
                return 0
        added = 0
        for i, key in enumerate(keys):
            if self.store.generation != local_generation:
                break
            slot, gen, _, _, ready, _ = self.store.reserve_write_slot_info(key, touch_existing=False)
            if slot is None:
                if ready:
                    continue
                break
            ok = False
            try:
                if gen != local_generation:
                    break
                self.store.slab[slot].numpy()[:] = self._reader.buffer[i * self.size : (i + 1) * self.size]
                ok = True
            finally:
                committed, _, _ = self.store.finish_write_slot(slot, gen, ok)
            if not committed:
                break
            self.imported += 1
            added += 1
        return added

    def fetch(self, keys, generation, deadline):
        """Assemble only contiguous extensions, including chains split over several peers."""
        probes = {self._probe.submit(self.config.probe, host, keys): host for host in self.peers}
        done, _ = concurrent.futures.wait(probes, timeout=min(0.1, max(0.0, deadline - time.monotonic())))
        peers = {}
        for future in done:
            try:
                reply = future.result()
                if reply["layout"] == self.layout and len(reply["ready"]) == len(keys):
                    peers[probes[future]] = reply
            except (OSError, EOFError, ValueError, KeyError):
                self.failures += 1
        i = 0
        while peers and i < len(keys) and time.monotonic() < deadline and self.store.generation == generation:
            if self.store.is_key_ready(keys[i]):
                i += 1
                continue

            def span(host):
                ready = peers[host]["ready"][i : i + self.config.batch]
                return ready.index(False) if False in ready else len(ready)

            host = max(peers, key=lambda h: (span(h), not peers[h]["busy"]))
            n = span(host)
            if not n:
                self.misses += 1
                break
            try:
                self._read_pages(host, peers[host]["generation"], keys[i : i + n], generation)
            except Exception:
                self.failures += 1
                logger.warning("Cluster L2 read from %s failed", host, exc_info=True)
            if not self.store.is_key_ready(keys[i]):
                peers.pop(host)
            else:
                i += 1

    def defer(self, req, keys, now, deadline):
        """Called only by the scheduler. A miss never blocks its thread or retries forever."""
        signature = (self.store.generation, keys[0], keys[-1])
        if getattr(req, "_cluster_l2_probe", None) != signature:
            req._cluster_l2_probe = signature
            self.pending = {k: v for k, v in self.pending.items() if not v.done()}
            if len(self.pending) >= 16 or deadline <= now:
                return False
            if signature not in self.pending:
                self.pending[signature] = self._io.submit(self.fetch, tuple(keys), signature[0], deadline)
        future = self.pending.get(signature)
        return future is not None and not future.done() and now < deadline

    def close(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            if self.leases:
                self.leases.close()
            self._export.close()
        self._io.shutdown(wait=True, cancel_futures=True)
        self._probe.shutdown(wait=True, cancel_futures=True)
        self._reader.close()
