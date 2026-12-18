"""Cross-node CPU KV reuse. Transport adapted from deepseek41 (15b6de854).

Only metadata travels on the control connection.

One exporter per DP node serves the node-shared index. READs target a bounded
registered snapshot, never a reusable live slab address. A reader must receive
the final acknowledgement *after* local DMA completion before publishing any
bytes. If completion cannot be confirmed the exposed window stays isolated.
"""

from __future__ import annotations

import base64
from collections import Counter, OrderedDict
from queue import Empty, LifoQueue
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
    windows: int = 1
    continuous: bool = False
    max_pages: int = 16
    hints: bool = False

    def __post_init__(self):
        if self.windows not in (1, 4, 8) or self.max_pages not in (16, 32, 64):
            raise ValueError("Invalid Cluster L2 window count or page cap")
        if not 0 < self.batch <= self.max_pages or self.timeout <= 0:
            raise ValueError("Invalid Cluster L2 batch or timeout")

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
        return cls(
            nodes,
            ns,
            secret,
            int(os.getenv("LIGHTLLM_CLUSTER_L2_PORT", "18579")),
            windows=int(os.getenv("LIGHTLLM_CLUSTER_L2_WINDOWS", "1")),
            continuous=os.getenv("LIGHTLLM_CLUSTER_L2_CONTINUOUS") == "1",
            max_pages=int(os.getenv("LIGHTLLM_CLUSTER_L2_MAX_PAGES", "16")),
            hints=os.getenv("LIGHTLLM_CLUSTER_L2_HINT") == "1",
        )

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
        self.pending = None
        self.transport_timeout = 15.0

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
        # Unknown state must keep descriptors, handle and registration alive.
        self.pending = (handle, local, remote)
        limit = time.monotonic() + self.transport_timeout
        state = self.agent.transfer(handle)
        while state == "PROC" and time.monotonic() < limit:
            time.sleep(0.0001)
            state = self.agent.check_xfer_state(handle)
        if state != "DONE":
            raise IOError(f"NIXL READ did not confirm completion: {state}")
        self.agent.release_xfer_handle(handle)
        self.pending = None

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


# A transport failure can outlive the manager. Do not deregister or free a
# buffer still exposed to DMA. Recovery for unconfirmed operations is restart.
_QUARANTINED = []


class CpuClusterL2:
    """Exclusive leases on independent registered reader and snapshot windows."""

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
        self._readers = LifoQueue(config.windows)
        self._exports = LifoQueue(config.windows)
        self._io = concurrent.futures.ThreadPoolExecutor(config.windows, thread_name_prefix="cluster-read")
        self._probes = concurrent.futures.ThreadPoolExecutor(
            min(32, len(self.peers) * config.windows), thread_name_prefix="cluster-probe"
        )
        self._stats_lock = threading.Lock()
        self.stats = Counter()
        self._next_log = time.monotonic() + 30
        self._closing = threading.Event()
        self._server = _Server(self)
        self.ready = threading.Event()
        if background:
            # Agent discovery on busy hosts can take minutes. Keep local service available.
            self._startup = self._io.submit(self._start, window_type)
        else:
            self._start(window_type)

    def _start(self, window_type):
        try:
            for _ in range(self.config.windows):
                export = window_type(self.size * self.config.batch)
                self._exports.put(export)
                export.buffer.fill(0)
                reader = window_type(self.size * self.config.batch)
                if isinstance(reader, NixlWindow):
                    reader.transport_timeout = self.config.timeout
                self._readers.put(reader)
            self._thread = threading.Thread(target=self._server.serve_forever, args=(0.1,), daemon=True)
            self._thread.start()
        except Exception:
            logger.exception("Cluster L2 initialization failed, continuing with local cache")
            self._server.server_close()
            self._drain()
            return
        self.ready.set()
        logger.info("Cluster L2 ready on %s", self.node)

    def close(self):
        self._closing.set()
        self._io.shutdown(wait=True)
        self._probes.shutdown(wait=True)
        if self.ready.is_set():
            self.ready.clear()
            self._server.shutdown()
            self._thread.join()
            self._server.server_close()
        self._drain()
        self._count("close", force=True)

    def record_entry_timeout(self):
        self._count("manager_entry_timeout")

    @property
    def imported(self):
        return self.stats["imported"]

    @property
    def exported(self):
        return self.stats["exported"]

    @property
    def busy(self):
        return self.stats["busy"]

    @property
    def timeouts(self):
        return self.stats["timeouts"]

    def _drain(self):
        for pool in (self._readers, self._exports):
            while True:
                try:
                    window = pool.get_nowait()
                except Empty:
                    break
                window.close()

    def _count(self, key, n=1, *, force=False):
        with self._stats_lock:
            self.stats[key] += n
            now = time.monotonic()
            if not force and now < self._next_log:
                return
            self._next_log = now + 30
            summary = dict(self.stats)
        logger.info("Cluster L2 cumulative %s", json.dumps(summary, sort_keys=True))

    def _latency(self, stage, start):
        ms = (time.monotonic() - start) * 1000
        bucket = next((n for n in (1, 5, 10, 25, 50, 100, 500) if ms <= n), "inf")
        self._count(f"{stage}_ms_bin_{bucket}")

    def _quarantine(self, window, role):
        _QUARANTINED.append(window)
        key = f"{role}_quarantined"
        self._count(key, force=True)
        logger.error(
            "Cluster L2 %s isolated %d/%d windows, falling back to local when exhausted",
            role,
            self.stats[key],
            self.config.windows,
        )

    def _release_reader(self, reader):
        if getattr(reader, "pending", None) is not None:
            self._quarantine(reader, "reader")
        elif self._closing.is_set():
            reader.close()
        else:
            self._readers.put_nowait(reader)

    @contextlib.contextmanager
    def _locked(self):
        self.client.lock.acquire_sleep1ms()
        try:
            yield
        finally:
            self.client.lock.release()

    def _snapshot(self, keys, window):
        pins = []
        try:
            with self._locked():
                for key in keys:
                    slot, _ = self.client.query_one_page(key)
                    if slot is None:
                        return False
                    pins.append(slot)
            for i, slot in enumerate(pins):
                window.buffer[i * self.size : (i + 1) * self.size] = self.pages[slot]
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
        while True:
            msg = cfg.recv(sock)
            keys = msg["keys"]
            probe = msg["op"] == "probe"
            if (
                msg["ns"] != cfg.namespace
                or msg["layout"] != self.layout
                or not isinstance(keys, list)
                or not 0 < len(keys) <= (65 if probe else cfg.batch)
                or any(type(k) is not int or not 0 <= k < 2 ** 128 for k in keys)
            ):
                return
            reply = dict(nonce=msg["nonce"], layout=self.layout)
            with self._text_lock:
                allowed = next((i for i, key in enumerate(keys) if key not in self._text_keys), len(keys))
            if probe:
                count = 0
                with self._locked():
                    for key in keys[:allowed]:
                        index = self.client.page_hash_dict.get(key)
                        if index is None or not self.client.page_items.linked_items[index].is_data_ready():
                            break
                        count += 1
                cfg.send(sock, dict(**reply, count=count))
                return
            if msg["op"] != "read" or allowed != len(keys):
                cfg.send(sock, dict(**reply, ok=False))
                return
            try:
                window = self._exports.get_nowait()
            except Empty:
                self._count("export_busy")
                cfg.send(sock, dict(**reply, ok=False, busy=True))
                return
            exposed = False
            stream = cfg.continuous and msg.get("stream") is True
            try:
                start = time.monotonic()
                if not self._snapshot(keys, window):
                    self._count("snapshot_miss")
                    cfg.send(sock, dict(**reply, ok=False))
                    return
                self._latency("snapshot", start)
                ticket = secrets.token_hex(16)
                exposed = True
                cfg.send(
                    sock,
                    dict(
                        **reply,
                        ok=True,
                        ticket=ticket,
                        agent=window.name,
                        addr=window.address,
                        meta=window.metadata,
                        stream=stream,
                    ),
                )
                if cfg.recv(sock) != {"read": ticket}:
                    return
                exposed = False
                # The read ACK confirms completion. Make this window available
                # before granting the reader permission to continue.
            finally:
                if exposed:
                    self._quarantine(window, "export")
                else:
                    self._exports.put_nowait(window)
            cfg.send(sock, {"commit": ticket})
            self._count("exported", len(keys))
            logger.info("Cluster L2 exported %d CPU pages", len(keys))
            if not stream:
                return

    def _probe(self, host, keys, deadline):
        start = time.monotonic()
        if start >= deadline:
            return 0
        self._count("probes")
        try:
            with self.config.request(host, "probe", keys, layout=self.layout) as (_, reply):
                count = reply["count"]
                if reply["layout"] == self.layout and type(count) is int and 0 < count <= len(keys):
                    return count
        except socket.timeout:
            self._count("probe_timeout")
            return None
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            self._count("probe_error")
        finally:
            self._latency("probe", start)
        return 0

    def _candidates(self, keys, deadline, hint, skip):
        hosts = [h for h in self.peers if h != skip]
        retry = []
        if hint in hosts:
            self._count("hint_probes")
            hosts.remove(hint)
            count = self._probe(hint, keys, deadline)
            if count:
                self._count("hint_hits")
                yield hint, count
            elif count is None:
                retry.append(hint)
        if self.config.continuous:
            probes = {self._probes.submit(self._probe, h, keys, deadline): h for h in hosts}
            # Every submitted job has a bounded socket timeout. Do not accumulate
            # stale probes across requests when a peer is down.
            results = []
            for f in concurrent.futures.as_completed(probes):
                n = f.result()
                if n:
                    results.append((probes[f], n))
                elif n is None:
                    retry.append(probes[f])
            yield from sorted(results, key=lambda item: -item[1])
            # A missed 15 ms probe is not a negative cache lookup. Only if
            # every alternative failed, retry one timed-out peer once.
            if retry and time.monotonic() + 0.015 < deadline:
                self._count("probe_retry")
                n = self._probe(retry[0], keys, deadline)
                if n:
                    yield retry[0], n
        else:
            # Preserve serial, first-full-match lookup for the baseline.
            matches = []
            for host in hosts:
                n = self._probe(host, keys, deadline)
                if n == len(keys):
                    yield host, n
                elif n:
                    matches.append((host, n))
            yield from sorted(matches, key=lambda item: -item[1])

    @contextlib.contextmanager
    def _read_request(self, peer, keys, stream):
        cfg = self.config
        if stream is None:
            with cfg.request(peer, "read", keys, layout=self.layout, stream=cfg.continuous) as result:
                yield result
        else:
            nonce = secrets.token_hex(16)
            cfg.send(stream, dict(ns=cfg.namespace, nonce=nonce, op="read", keys=keys, layout=self.layout, stream=True))
            reply = cfg.recv(stream)
            if reply["nonce"] != nonce:
                raise ValueError("Unexpected L2 stream response")
            yield stream, reply

    def _read_prefix(self, reader, peer, keys, deadline, cursor):
        cfg = self.config
        part = keys[: cfg.batch]
        start = time.monotonic()
        self._count("reads")
        with self._read_request(peer, part, cursor.get("sock")) as (sock, reply):
            if not reply["ok"] or reply["layout"] != self.layout:
                self._count("remote_busy" if reply.get("busy") else "remote_miss")
                return 0
            dma = time.monotonic()
            reader.read(peer, reply, len(part) * self.size)
            self._latency("dma", dma)
            cfg.send(sock, {"read": reply["ticket"]})
            if cfg.recv(sock) != {"commit": reply["ticket"]}:
                self._count("commit_error")
                return 0
            self._latency("read", start)
            self._count("received", len(part))
            logger.info("Cluster L2 received %d pages from %s", len(part), peer)
            if len(keys) > len(part) and time.monotonic() < deadline:
                cursor.update(peer=peer, remaining=len(keys) - len(part))
                if reply.get("stream") and "sock" not in cursor:
                    # Preserve the established control connection across batches.
                    cursor["sock"] = sock.dup()
                    cursor["sock"].settimeout(cfg.timeout)
            return len(part)

    @staticmethod
    def _reset(cursor):
        sock = cursor.get("sock")
        cursor.clear()
        if sock is not None:
            sock.close()

    def _fetch(self, reader, keys, deadline, cursor, hint, at_cap):
        previous = cursor.get("peer")

        def candidates():
            if previous:
                yield previous, cursor["remaining"]
            yield from self._candidates(keys, deadline, hint, previous)

        for peer, length in candidates():
            if time.monotonic() >= deadline:
                break
            if at_cap and length == len(keys):
                self._count("probe_beyond_cap")
            try:
                n = self._read_prefix(reader, peer, keys[: min(length, len(keys) - int(at_cap))], deadline, cursor)
                if n:
                    if length <= n or (at_cap and n == len(keys) - 1):
                        self._reset(cursor)
                    return n
            except (OSError, EOFError, KeyError, ValueError, TypeError, RuntimeError):
                self._count("read_error")
                if getattr(reader, "pending", None) is not None:
                    raise
            self._reset(cursor)
            self._count("peer_rejected")
            if not (self.config.continuous or self.config.windows > 1 or hint):
                break
        return 0

    def _late(self, reader, cursor, future):
        try:
            if not future.cancelled():
                self._count("late_pages", future.result())
        except Exception:
            self._count("late_errors")
        finally:
            self._reset(cursor)
            self._release_reader(reader)

    def extend(self, hashes, ends, pages, budget=0.1, hint=None):
        """Append held slots for contiguous full pages only. Late IO cannot publish."""
        if not self.ready.is_set() or self._closing.is_set():
            return
        start = end = len(pages)
        cfg = self.config
        while end < min(len(hashes), start + cfg.max_pages) and ends[end] == (end + 1) * 8192:
            end += 1
        if start == end:
            return
        self._count("eligible")
        if budget <= 0:
            self._count("budget_exhausted")
            return
        if not cfg.hints or hint not in self.peers:
            hint = None
        else:
            self._count("hint_eligible")
        try:
            reader = self._readers.get_nowait()
        except Empty:
            self._count("busy")
            return
        begin = time.monotonic()
        deadline = begin + budget
        release = True
        cursor = {}
        outcomes = Counter()
        beyond = cfg.continuous and end < len(hashes) and ends[end] == (end + 1) * 8192
        try:
            while len(pages) < end and time.monotonic() < deadline:
                stop = end + int(beyond) if cfg.continuous else min(end, len(pages) + cfg.batch)
                keys = list(hashes[len(pages) : stop])
                future = self._io.submit(self._fetch, reader, keys, deadline, cursor, hint, beyond)
                try:
                    count = future.result(timeout=max(0, deadline - time.monotonic()))
                except concurrent.futures.TimeoutError:
                    self._count("timeouts")
                    release = False
                    future.add_done_callback(lambda f: self._late(reader, cursor, f))
                    return
                hint = None
                if not count:
                    return
                for i, key in enumerate(keys[:count]):
                    if time.monotonic() >= deadline:
                        self._count("expired_before_import", count - i)
                        return
                    buf = reader.buffer[i * self.size : (i + 1) * self.size]
                    copy_start = time.monotonic()
                    try:
                        slot = self.client.import_ready_page(key, buf, outcomes=outcomes)
                    except Exception:
                        self._count("import_exception_pages", count - i)
                        raise
                    self._latency("import", copy_start)
                    if slot is None:
                        self._count("discarded_tail", count - i - 1)
                        return
                    pages.append(slot)
        except Exception:
            self._count("errors")
            logger.warning("Cluster L2 read failed, retaining matched prefix", exc_info=True)
        finally:
            if release:
                self._reset(cursor)
                self._release_reader(reader)
            for reason, value in outcomes.items():
                self._count(reason, value)
            self._latency("extend", begin)
            added = len(pages) - start
            if added:
                self._count("imported", added)
                self._count("new_tokens", (added - outcomes["local_ready"] - outcomes["concurrent_ready"]) * 8192)
                if added == cfg.max_pages:
                    self._count("at_cap")
                logger.info("Cluster L2 matched %d additional CPU pages", added)
