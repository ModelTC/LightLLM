"""Cross-node CPU KV reuse. Transport adapted from deepseek41 (15b6de854).

Only metadata travels on the control connection.

One exporter per DP node serves the node-shared index. READs target a bounded
registered snapshot, never a reusable live slab address. A reader must receive
the final acknowledgement *after* local DMA completion before publishing any
bytes. A disconnected or timed-out reader can therefore never commit a torn
page, even when its export window is immediately recycled.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import concurrent.futures
import contextlib
import hashlib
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
from dataclasses import dataclass, field, replace

import numpy as np

logger = logging.getLogger(__name__)
MAX_FRAME = 1 << 20


@dataclass(frozen=True)
class ClusterConfig:
    nodes: tuple[str, ...]
    namespace: str
    secret: bytes = field(repr=False)
    port: int = 18579
    timeout: float = 15.0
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
        timeout = 0.015 if op == "probe" else self.timeout
        with socket.create_connection((host, self.port), timeout=timeout) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send(sock, dict(ns=self.namespace, nonce=nonce, op=op, keys=keys, **kwargs))
            reply = self.recv(sock)
            if reply["nonce"] != nonce:
                raise ValueError("Unexpected L2 response")
            yield sock, reply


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


class CpuClusterL2:
    """One bounded reader and one snapshot exporter per P cache manager."""

    @classmethod
    def from_env(cls, args, client):
        if args.run_mode != "prefill" or not args.enable_cpu_cache:
            return None
        cfg = ClusterConfig.from_env()
        if cfg is None:
            return None
        model = json.loads((Path(args.model_dir) / "config.json").read_text())
        if (
            model.get("model_type") not in ("deepseek_v4", "deepseek_v41")
            or args.dp != args.tp
            or args.linear_att_hash_page_size != 512
            or args.linear_att_page_block_num != 16
            or args.cpu_cache_token_page_size != 8192
        ):
            raise ValueError("Cluster L2 requires DSV4/V41 prefill, DP=TP and 512x16 pages")
        layout = [
            model,
            str(args.data_type),
            args.page_size,
            args.cpu_cache_token_page_size,
            args.linear_att_ssm_data_type,
            str(getattr(args, "quant_type", None)),
        ]
        node = os.environ["LIGHTLLM_CLUSTER_L2_NODE"]
        if args.nnodes == 2:
            # NODES is ordered P0,P1,P2,P3. Only reorder peers, never relay bytes.
            if len(cfg.nodes) % 2 or cfg.nodes.index(node) % 2 != args.node_rank:
                raise ValueError("Order cluster nodes by group, then by node_rank")
            pos = cfg.nodes.index(node)
            partner = cfg.nodes[pos ^ 1]
            other = [h for h in cfg.nodes if h not in (node, partner)]
            if args.node_rank == 1:
                other.reverse()
            cfg = replace(cfg, nodes=(node, partner, *other))
        return cls(client, cfg, node, layout, background=True)

    def __init__(self, client, config, node, layout, window_type=NixlWindow, *, background=False):
        if node not in config.nodes or len(config.nodes) < 2:
            raise ValueError("Cluster L2 needs a local node and at least one peer")
        self.client, self.config, self.node = client, config, node
        self.peers = [h for h in config.nodes if h != node]
        self.pages = client.cpu_kv_cache_tensor.view(client.page_num, -1).numpy()
        if self.pages.dtype != np.uint8 or not self.pages.flags.c_contiguous:
            raise ValueError("Expected contiguous byte pages")
        self.size = self.pages.shape[1]
        self.layout = hashlib.sha256(json.dumps(["v41-host-1", layout, self.size], sort_keys=True).encode()).hexdigest()
        self._text_keys = OrderedDict()
        self._text_lock = threading.Lock()
        self._export_lock = threading.Lock()
        self._gate = threading.BoundedSemaphore(1)
        self._io = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="cluster-read")
        self.imported = self.exported = self.busy = self.timeouts = 0
        self._server = _Server(self)
        self.ready = threading.Event()
        if background:
            # Agent discovery on busy hosts can take minutes. Keep local service available.
            self._startup = self._io.submit(self._start, window_type)
        else:
            self._start(window_type)

    def _start(self, window_type):
        try:
            self._export = window_type(self.size * self.config.batch)
            self._export.buffer.fill(0)
            self._reader = window_type(self.size * self.config.batch)
            self._thread = threading.Thread(target=self._server.serve_forever, args=(0.1,), daemon=True)
            self._thread.start()
        except Exception:
            logger.exception("Cluster L2 initialization failed, continuing with local cache")
            self._server.server_close()
            for name in ("_reader", "_export"):
                if hasattr(self, name):
                    getattr(self, name).close()
            return
        self.ready.set()
        logger.info("Cluster L2 ready on %s", self.node)

    def close(self):
        self._io.shutdown(wait=True)
        if not self.ready.is_set():
            return
        self.ready.clear()
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()
        self._reader.close()
        self._export.close()

    @contextlib.contextmanager
    def _locked(self):
        self.client.lock.acquire_sleep1ms()
        try:
            yield
        finally:
            self.client.lock.release()

    def _snapshot(self, keys):
        pins = []
        try:
            with self._locked():
                for key in keys:
                    slot, _ = self.client.query_one_page(key)
                    if slot is None:
                        return False
                    pins.append(slot)
            for i, slot in enumerate(pins):
                self._export.buffer[i * self.size : (i + 1) * self.size] = self.pages[slot]
            return True
        finally:
            with self._locked():
                self.client.deref_pages(pins)

    def track_text(self, mm, hashes, ends):
        """Only export full keys observed on a text-only request in this service."""
        if mm is not None and (mm.images or mm.audios):
            return False
        with self._text_lock:
            for i, (key, end) in enumerate(zip(hashes, ends), 1):
                if end != i * 8192:
                    break
                self._text_keys[key] = None
                self._text_keys.move_to_end(key)
            while len(self._text_keys) > self.client.page_num * 2:
                self._text_keys.popitem(last=False)
        return True

    def serve(self, sock):
        cfg = self.config
        msg = cfg.recv(sock)
        keys = msg["keys"]
        if (
            msg["ns"] != cfg.namespace
            or msg["layout"] != self.layout
            or not isinstance(keys, list)
            or not 0 < len(keys) <= cfg.batch
            or any(type(k) is not int or not 0 <= k < 2 ** 128 for k in keys)
        ):
            return
        reply = dict(nonce=msg["nonce"], layout=self.layout)
        with self._text_lock:
            allowed = next((i for i, key in enumerate(keys) if key not in self._text_keys), len(keys))
        if msg["op"] == "probe":
            count = 0
            with self._locked():
                for key in keys[:allowed]:
                    index = self.client.page_hash_dict.get(key)
                    if index is None or not self.client.page_items.linked_items[index].is_data_ready():
                        break
                    count += 1
            cfg.send(sock, dict(**reply, count=count))
            return
        if msg["op"] != "read" or allowed != len(keys) or not self._export_lock.acquire(False):
            cfg.send(sock, dict(**reply, ok=False))
            return
        try:
            if not self._snapshot(keys):
                cfg.send(sock, dict(**reply, ok=False))
                return
            ticket = secrets.token_hex(16)
            window = self._export
            cfg.send(
                sock,
                dict(**reply, ok=True, ticket=ticket, agent=window.name, addr=window.address, meta=window.metadata),
            )
            if cfg.recv(sock) == {"read": ticket}:
                cfg.send(sock, {"commit": ticket})
                self.exported += len(keys)
                logger.info("Cluster L2 exported %d CPU pages", len(keys))
        finally:
            self._export_lock.release()

    def _fetch(self, keys, deadline):
        cfg = self.config
        best, peer = 0, None
        for host in self.peers:
            if time.monotonic() >= deadline:
                return 0
            try:
                with cfg.request(host, "probe", keys, layout=self.layout) as (_, reply):
                    if reply["layout"] == self.layout and best < reply["count"] <= len(keys):
                        best, peer = reply["count"], host
                        if best == len(keys):
                            break
            except (OSError, EOFError, ValueError, KeyError):
                continue
        if not best or time.monotonic() >= deadline:
            return 0
        with cfg.request(peer, "read", keys[:best], layout=self.layout) as (sock, reply):
            if not reply["ok"] or reply["layout"] != self.layout:
                return 0
            self._reader.read(peer, reply, best * self.size)
            cfg.send(sock, {"read": reply["ticket"]})
            if cfg.recv(sock) != {"commit": reply["ticket"]}:
                return 0
            logger.info("Cluster L2 received %d pages from %s", best, peer)
            return best

    def extend(self, hashes, ends, pages, budget=0.1):
        """Append held slots for contiguous full pages only. Late IO cannot publish."""
        if not self.ready.is_set():
            return
        start = len(pages)
        end = start
        while end < min(len(hashes), start + 16) and ends[end] == (end + 1) * 8192:
            end += 1
        if start == end or budget <= 0:
            return
        if not self._gate.acquire(False):
            self.busy += 1
            return
        deadline = time.monotonic() + budget
        release = True
        try:
            while len(pages) < end and time.monotonic() < deadline:
                keys = hashes[len(pages) : min(end, len(pages) + self.config.batch)]
                future = self._io.submit(self._fetch, keys, deadline)
                try:
                    count = future.result(timeout=max(0, deadline - time.monotonic()))
                except concurrent.futures.TimeoutError:
                    self.timeouts += 1
                    release = False
                    future.add_done_callback(lambda _: self._gate.release())
                    return
                if not count:
                    return
                for i, key in enumerate(keys[:count]):
                    if time.monotonic() >= deadline:
                        return
                    buf = self._reader.buffer[i * self.size : (i + 1) * self.size]
                    slot = self.client.import_ready_page(key, buf)
                    if slot is None:
                        return
                    pages.append(slot)
                    self.imported += 1
        except Exception:
            logger.warning("Cluster L2 read failed, retaining matched prefix", exc_info=True)
        finally:
            if release:
                self._gate.release()
            if len(pages) > start:
                logger.info("Cluster L2 matched %d additional CPU pages", len(pages) - start)
