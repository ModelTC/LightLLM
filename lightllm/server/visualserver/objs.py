from dataclasses import dataclass
import hashlib
import hmac
import os
import secrets
import socket
from typing import Any, Optional

import rpyc
from rpyc.core.stream import SocketStream
from rpyc.utils.authenticators import AuthenticationError

from lightllm.utils.log_utils import init_logger
from lightllm.utils.pd_wire_codec import resolve_pd_control_auth_token

logger = init_logger(__name__)

# Hardened RPyC config: disable unrestricted pickle, setattr, delattr, and all non-exposed attribute access.
# RPyC requires allow_getattr=True to invoke exposed_* methods; with allow_all_attrs=False and
# allow_public_attrs=False, only explicit exposed_* entry points are reachable.
rpyc_config = {
    "allow_pickle": False,
    "allow_all_attrs": False,
    "allow_public_attrs": False,
    "allow_getattr": True,
    "allow_setattr": False,
    "allow_delattr": False,
    "sync_request_timeout": 600,
}

_VISUAL_AUTH_NONCE_BYTES = 16
_VISUAL_AUTH_MAC_BYTES = 32
_VISUAL_AUTH_TIMEOUT_SEC = 10.0


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise EOFError("Connection closed during visual RPyC authentication handshake")
        buf.extend(chunk)
    return bytes(buf)


def resolve_visual_rpyc_bind_host(args: Any = None) -> str:
    env_host = os.getenv("LIGHTLLM_VISUAL_RPYC_HOST", "").strip()
    if env_host:
        return env_host
    internal_host = getattr(args, "internal_bind_host", None) if args is not None else None
    if isinstance(internal_host, str) and internal_host.strip():
        return internal_host.strip()
    host = getattr(args, "host", None) if args is not None else None
    if isinstance(host, str) and host.strip():
        return host.strip()
    return "127.0.0.1"


def make_visual_rpyc_authenticator(args: Any = None):
    """Return a challenge-response HMAC socket authenticator when a PD control secret is configured."""
    token = resolve_pd_control_auth_token(args)
    if not token:
        return None
    key_bytes = token.encode("utf-8")

    def _authenticate(sock: socket.socket):
        prev_timeout = sock.gettimeout()
        sock.settimeout(_VISUAL_AUTH_TIMEOUT_SEC)
        try:
            nonce = secrets.token_bytes(_VISUAL_AUTH_NONCE_BYTES)
            sock.sendall(nonce)
            provided_mac = _recv_exact(sock, _VISUAL_AUTH_MAC_BYTES)
            expected_mac = hmac.new(key_bytes, nonce, hashlib.sha256).digest()
            if not hmac.compare_digest(provided_mac, expected_mac):
                raise AuthenticationError("Invalid visual RPyC authentication MAC")
        except AuthenticationError:
            raise
        except Exception as exc:
            raise AuthenticationError(f"Visual RPyC authentication handshake failed: {type(exc).__name__}") from exc
        finally:
            sock.settimeout(prev_timeout)
        return sock, token

    return _authenticate


def connect_visual_rpyc(host: str, port: int, args: Any = None, *, config: Optional[dict] = None) -> rpyc.Connection:
    """Connect to a VisualOnlyManager RPyC endpoint, authenticating when a control token is configured."""
    cfg = rpyc_config if config is None else config
    token = resolve_pd_control_auth_token(args)
    if not token:
        return rpyc.connect(host, port, config=cfg)

    key_bytes = token.encode("utf-8")
    sock = socket.create_connection((host, port), timeout=_VISUAL_AUTH_TIMEOUT_SEC)
    try:
        nonce = _recv_exact(sock, _VISUAL_AUTH_NONCE_BYTES)
        mac = hmac.new(key_bytes, nonce, hashlib.sha256).digest()
        sock.sendall(mac)
        sock.settimeout(None)
        return rpyc.connect_stream(SocketStream(sock), config=cfg)
    except Exception:
        sock.close()
        raise


@dataclass
class VIT_Obj:
    node_id: int
    host_ip: str
    port: int

    def to_log_str(self):
        return f"VIT host_ip_port: {self.host_ip}:{self.port}, node_id: {self.node_id}"
