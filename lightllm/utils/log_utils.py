# Adapted from
# https://github.com/skypilot-org/skypilot/blob/86dc0f6283a335e4aa37b3c10716f90999f48ab6/sky/sky_logging.py
"""Logging configuration for LightLLM."""
import logging
import sys
import os
import time
from typing import Optional

_FORMAT = "%(levelname)s %(asctime)s %(node_role)s%(node_tag)s[%(filename)s:%(lineno)d] %(message)s"
_DATE_FORMAT = "%m-%d %H:%M:%S"

_LOG_LEVEL = os.environ.get("LIGHTLLM_LOG_LEVEL", "info")
_LOG_LEVEL = getattr(logging, _LOG_LEVEL.upper(), 0)
_LOG_DIR = os.environ.get("LIGHTLLM_LOG_DIR", None)
_LOG_NODE_ROLE = os.environ.get("LIGHTLLM_LOG_NODE_ROLE", "")
_LOG_NODE_TAG = os.environ.get("LIGHTLLM_LOG_NODE_TAG", "")

_PD_NODE_ROLE_MARKERS = {
    "prefill": "P",
    "decode": "D",
}

_NOISY_THIRD_PARTY_LOGGERS = (
    "hypercorn",
    "hypercorn.access",
    "hypercorn.error",
    "uvicorn",
    "uvicorn.access",
    "uvicorn.error",
    "httpx",
    "httpcore",
    "urllib3",
    "aiohttp",
    "asyncio",
    "rpyc",
    "PIL",
    "filelock",
    "multipart",
    "fsspec",
    "triton",
    "torch._dynamo",
    "torch._inductor",
    "zmq",
    "websockets",
    "huggingface_hub",
    "transformers",
    "openai",
    "anthropic",
)


def clamp_third_party_loggers(level: int = logging.WARNING) -> None:
    """Keep third-party libraries quiet even when LIGHTLLM_LOG_LEVEL=DEBUG."""
    for name in _NOISY_THIRD_PARTY_LOGGERS:
        third_party_logger = logging.getLogger(name)
        third_party_logger.setLevel(level)
        if name in ("hypercorn.access", "uvicorn.access"):
            third_party_logger.disabled = True
    py_root = logging.getLogger()
    if py_root.level < level:
        py_root.setLevel(level)


def set_log_node_role(run_mode: str):
    """Add a P/D marker to logs and propagate it to child processes."""
    global _LOG_NODE_ROLE
    _LOG_NODE_ROLE = _PD_NODE_ROLE_MARKERS.get(run_mode, "")
    if _LOG_NODE_ROLE:
        os.environ["LIGHTLLM_LOG_NODE_ROLE"] = _LOG_NODE_ROLE
    else:
        os.environ.pop("LIGHTLLM_LOG_NODE_ROLE", None)


def set_log_node_tag(node_tag: Optional[str]):
    """Add a node identity tag (e.g. host:port or pod name) to logs and propagate it to child processes."""
    global _LOG_NODE_TAG
    cleaned = str(node_tag).strip() if node_tag is not None else ""
    _LOG_NODE_TAG = cleaned
    if _LOG_NODE_TAG:
        os.environ["LIGHTLLM_LOG_NODE_TAG"] = _LOG_NODE_TAG
    else:
        os.environ.pop("LIGHTLLM_LOG_NODE_TAG", None)


class NewLineFormatter(logging.Formatter):
    """Adds logging prefix to newlines to align multi-line messages."""

    def __init__(self, fmt, datefmt=None):
        logging.Formatter.__init__(self, fmt, datefmt)

    def format(self, record):
        record.node_role = f"[{_LOG_NODE_ROLE}] " if _LOG_NODE_ROLE else ""
        record.node_tag = f"[{_LOG_NODE_TAG}] " if _LOG_NODE_TAG else ""
        msg = logging.Formatter.format(self, record)
        if record.message != "":
            parts = msg.split(record.message)
            msg = msg.replace("\n", "\r\n" + parts[0])
        return msg


_root_logger = logging.getLogger("lightllm")
_default_handler = None
_default_file_handler = None
_inference_log_file_handler = {}


def _setup_logger():
    _root_logger.setLevel(_LOG_LEVEL)
    global _default_handler
    global _default_file_handler
    fmt = NewLineFormatter(_FORMAT, datefmt=_DATE_FORMAT)

    if _default_handler is None:
        _default_handler = logging.StreamHandler(sys.stdout)
        _default_handler.flush = sys.stdout.flush  # type: ignore
        _default_handler.setLevel(_LOG_LEVEL)
        _root_logger.addHandler(_default_handler)

    if _default_file_handler is None and _LOG_DIR is not None:
        if not os.path.exists(_LOG_DIR):
            try:
                os.makedirs(_LOG_DIR)
            except OSError as e:
                _root_logger.warn(f"Error creating directory {_LOG_DIR} : {e}")
        _default_file_handler = logging.FileHandler(_LOG_DIR + "/default.log")
        _default_file_handler.setLevel(_LOG_LEVEL)
        _default_file_handler.setFormatter(fmt)
        _root_logger.addHandler(_default_file_handler)

    _default_handler.setFormatter(fmt)
    # Setting this will avoid the message
    # being propagated to the parent logger.
    _root_logger.propagate = False
    clamp_third_party_loggers()


# The logger is initialized when the module is imported.
# This is thread-safe as the module is only imported once,
# guaranteed by the Python GIL.
_setup_logger()


def init_logger(name: str):
    pid = os.getpid()
    # Use the same settings as above for root logger
    logger = logging.getLogger(name)
    logger.setLevel(_LOG_LEVEL)
    logger.addHandler(_default_handler)
    if _LOG_DIR is not None and pid is None:
        logger.addHandler(_default_file_handler)
    elif _LOG_DIR is not None:
        if _inference_log_file_handler.get(pid, None) is not None:
            logger.addHandler(_inference_log_file_handler[pid])
        else:
            if not os.path.exists(_LOG_DIR):
                try:
                    os.makedirs(_LOG_DIR)
                except OSError as e:
                    _root_logger.warn(f"Error creating directory {_LOG_DIR} : {e}")
            _inference_log_file_handler[pid] = logging.FileHandler(_LOG_DIR + f"/process.{pid}.log")
            _inference_log_file_handler[pid].setLevel(_LOG_LEVEL)
            _inference_log_file_handler[pid].setFormatter(NewLineFormatter(_FORMAT, datefmt=_DATE_FORMAT))
            _root_logger.addHandler(_inference_log_file_handler[pid])
            logger.addHandler(_inference_log_file_handler[pid])
    logger.propagate = False
    return logger


_log_time_mark_dict = {}


def log_time_ready(mark_name, time_count: int):
    """
    time_count 间隔时间超过多少s调用该函数会返回True，否则返回False
    用于控制一些日志输出的频率
    """
    global _log_time_mark_dict

    if mark_name not in _log_time_mark_dict:
        _log_time_mark_dict[mark_name] = time.time()
        return False
    cur_time_mark = time.time()
    if cur_time_mark - _log_time_mark_dict[mark_name] >= time_count:
        _log_time_mark_dict[mark_name] = cur_time_mark
        return True
    else:
        return False


class LogThrottle:
    """Rate-limit repetitive log messages per key while counting suppressed entries."""

    def __init__(self, interval_sec: float = 30.0, max_keys: int = 256):
        self.interval_sec = float(interval_sec)
        self.max_keys = int(max_keys)
        self._state: dict[object, tuple[float, int]] = {}

    def allow(self, key: object, now: Optional[float] = None) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else float(now)
        entry = self._state.get(key)
        if entry is None:
            if len(self._state) >= self.max_keys:
                self._state.clear()
            self._state[key] = (ts, 0)
            return True, 0
        last_ts, suppressed = entry
        if ts - last_ts >= self.interval_sec:
            self._state[key] = (ts, 0)
            return True, suppressed
        self._state[key] = (last_ts, suppressed + 1)
        return False, 0

    def reset(self, key: object) -> None:
        self._state.pop(key, None)

    def clear(self) -> None:
        self._state.clear()

    def reset_prefix(self, prefix: object) -> None:
        for key in [k for k in self._state if k == prefix or (isinstance(k, tuple) and k and k[0] == prefix)]:
            self._state.pop(key, None)
