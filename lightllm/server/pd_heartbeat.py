"""Detect scheduling gaps on the event loop handling PD WebSockets."""

import asyncio


class PDHeartbeatLag:
    SAMPLE_SECONDS = 1
    STALL_SECONDS = 15  # One normal peer heartbeat interval.

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.last_tick = loop.time()
        self.last_gap = (self.last_tick, self.last_tick)
        self.timer = loop.call_later(self.SAMPLE_SECONDS, self._tick)

    def _tick(self):
        now = self.loop.time()
        if now - self.last_tick >= self.STALL_SECONDS:
            self.last_gap = (self.last_tick, now)
        self.last_tick = now
        self.timer = self.loop.call_later(self.SAMPLE_SECONDS, self._tick)

    def stalled_during(self, read_started: float) -> bool:
        # The overdue timer may run before or after the read deadline. Use the
        # asyncio loop clock throughout (also used by AnyIO's asyncio backend).
        start, end = self.last_gap
        return (
            end - max(start, read_started) >= self.STALL_SECONDS
            or self.loop.time() - max(self.last_tick, read_started) >= self.STALL_SECONDS
        )

    def close(self):
        self.timer.cancel()
