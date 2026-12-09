import atomics
import math
import os
import sys
import time
from multiprocessing import shared_memory
from lightllm.utils.log_utils import init_logger
from lightllm.utils.shm_utils import create_or_link_shm_strict_size

logger = init_logger(__name__)

_LOCK_FREE = 0
_LOCK_HELD = 1
_LOCK_POISONED = 2
DEFAULT_ATOMIC_SHM_LOCK_TIMEOUT_SEC = 30.0
DEFAULT_ATOMIC_SHM_LOCK_LIVENESS_INTERVAL_SEC = 0.05


class AtomicShmLockDeadlockError(RuntimeError):
    """Raised when an AtomicShmLock holder died (SIGKILL) or acquisition exceeded timeout."""


def _parse_positive_float_env(env_name: str, default: float) -> float:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a positive finite float, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{env_name} must be a positive finite float, got {raw!r}")
    return value


def _pack_lock_word(state: int, pid: int) -> int:
    # Keep state in the first 32-bit int (buf.cast("i")[0]) and pid in the second (buf.cast("i")[1]).
    if sys.byteorder == "little":
        return ((pid & 0xFFFFFFFF) << 32) | (state & 0xFFFFFFFF)
    return ((state & 0xFFFFFFFF) << 32) | (pid & 0xFFFFFFFF)


def _unpack_lock_word(word: int) -> tuple[int, int]:
    if sys.byteorder == "little":
        return (word & 0xFFFFFFFF), ((word >> 32) & 0xFFFFFFFF)
    return ((word >> 32) & 0xFFFFFFFF), (word & 0xFFFFFFFF)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    # On Linux, a SIGKILLed child stays in zombie ('Z'/'X') state until reaped and
    # os.kill(pid, 0) still succeeds on zombies; inspect /proc/<pid>/stat to catch them.
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="ascii", errors="ignore") as f:
            stat = f.read()
        rparen = stat.rfind(")")
        if rparen != -1 and rparen + 2 < len(stat):
            if stat[rparen + 2] in ("Z", "X"):
                return False
    except FileNotFoundError:
        return False
    except OSError:
        pass
    return True


class AtomicShmLock:
    def __init__(
        self,
        lock_name: str,
        *,
        timeout_sec: float | None = None,
        liveness_check_interval_sec: float | None = None,
    ):
        self.lock_name = lock_name
        # 8-byte atomic word: int32[0]=state (0=free, 1=held, 2=poisoned), int32[1]=holder_pid.
        self.dest_size = 8
        self.timeout_sec = (
            _parse_positive_float_env("LIGHTLLM_ATOMIC_SHM_LOCK_TIMEOUT_SEC", DEFAULT_ATOMIC_SHM_LOCK_TIMEOUT_SEC)
            if timeout_sec is None
            else float(timeout_sec)
        )
        self.liveness_check_interval_sec = (
            _parse_positive_float_env(
                "LIGHTLLM_ATOMIC_SHM_LOCK_LIVENESS_INTERVAL_SEC", DEFAULT_ATOMIC_SHM_LOCK_LIVENESS_INTERVAL_SEC
            )
            if liveness_check_interval_sec is None
            else float(liveness_check_interval_sec)
        )

        def _init_lock(shm):
            shm.buf.cast("Q")[0] = 0

        self.shm = create_or_link_shm_strict_size(self.lock_name, self.dest_size, init_fn=_init_lock)
        return

    def _acquire(self, *, sleep_1ms: bool = False) -> None:
        my_pid = os.getpid()
        desired = _pack_lock_word(_LOCK_HELD, my_pid)
        with atomics.atomicview(buffer=self.shm.buf, atype=atomics.UINT) as a:
            # Fast path: single atomic CAS with zero syscalls when uncontended.
            res = a.cmpxchg_weak(0, desired)
            if res:
                return

            start_time = time.monotonic()
            next_liveness_check = start_time + self.liveness_check_interval_sec
            is_first_warn = True
            spin_count = 0

            while True:
                observed = res.expected
                cur_state, holder_pid = _unpack_lock_word(observed)
                if cur_state == _LOCK_POISONED:
                    raise AtomicShmLockDeadlockError(
                        f"AtomicShmLock {self.lock_name} is poisoned (dead/timed-out holder pid={holder_pid})"
                    )

                now = time.monotonic()
                if sleep_1ms:
                    if is_first_warn:
                        is_first_warn = False
                        logger.warning("acquire_sleep1ms wait for 1ms")
                    if now - start_time > 0.010:
                        logger.warning("acquire_sleep1ms wait more than 10ms")

                if (
                    cur_state == _LOCK_HELD
                    and holder_pid > 0
                    and holder_pid != my_pid
                    and now >= next_liveness_check
                ):
                    next_liveness_check = now + self.liveness_check_interval_sec
                    if not _is_pid_alive(holder_pid):
                        poisoned_word = _pack_lock_word(_LOCK_POISONED, holder_pid)
                        if a.cmpxchg_strong(observed, poisoned_word):
                            logger.error(
                                f"AtomicShmLock {self.lock_name} holder pid={holder_pid} is dead; poisoning lock"
                            )
                            raise AtomicShmLockDeadlockError(
                                f"AtomicShmLock {self.lock_name} holder pid={holder_pid} died while holding lock"
                            )

                elapsed = now - start_time
                if elapsed >= self.timeout_sec:
                    # Fail this acquisition without poisoning a live owner; reserve permanent poison
                    # strictly for confirmed dead holders so transient contention cannot brick the lock.
                    logger.error(
                        f"AtomicShmLock {self.lock_name} acquire timed out after {elapsed:.3f}s "
                        f"(state={cur_state}, holder_pid={holder_pid})"
                    )
                    raise AtomicShmLockDeadlockError(
                        f"AtomicShmLock {self.lock_name} acquire timed out after {elapsed:.3f}s "
                        f"(holder_pid={holder_pid})"
                    )

                if sleep_1ms:
                    time.sleep(0.001)
                else:
                    spin_count += 1
                    if spin_count >= 64:
                        time.sleep(0.0001 if spin_count < 256 else 0.001)

                res = a.cmpxchg_weak(0, desired)
                if res:
                    return

    def __enter__(self):
        self._acquire(sleep_1ms=False)

    def _release_lock(self):
        my_pid = os.getpid()
        expected = _pack_lock_word(_LOCK_HELD, my_pid)
        with atomics.atomicview(buffer=self.shm.buf, atype=atomics.UINT) as a:
            # Release via strong CAS so a concurrent dead-holder POISON transition is never erased.
            res = a.cmpxchg_strong(expected, 0)
            if res:
                return
            observed = res.expected
            cur_state, holder_pid = _unpack_lock_word(observed)
            if cur_state == _LOCK_POISONED:
                logger.error(
                    f"AtomicShmLock {self.lock_name} release skipped because lock is poisoned (holder_pid={holder_pid})"
                )
                return
            if cur_state == _LOCK_HELD:
                if holder_pid == 0:
                    # Legacy compatibility only when an external caller wrote raw state=1 without a PID.
                    if a.cmpxchg_strong(observed, 0):
                        return
                    cur_state, holder_pid = _unpack_lock_word(a.load())
                    if cur_state == _LOCK_POISONED:
                        logger.error(
                            f"AtomicShmLock {self.lock_name} release skipped because lock is poisoned "
                            f"(holder_pid={holder_pid})"
                        )
                        return
                else:
                    # Never unlock a lock owned by another PID; a stale/duplicate release must not
                    # break mutual exclusion for the active owner.
                    logger.error(
                        f"AtomicShmLock {self.lock_name} release rejected: held by pid={holder_pid}, "
                        f"caller pid={my_pid}"
                    )
                    return
        logger.error(f"AtomicShmLock {self.lock_name} released in unexpected state {cur_state} (expected 1)")

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._release_lock()
        return False

    # acquire_sleep1ms 和 release 是某些特定场景下主动使用进行锁获取的操作函数
    def acquire_sleep1ms(self):
        self._acquire(sleep_1ms=True)

    def release(self):
        self._release_lock()
        return
