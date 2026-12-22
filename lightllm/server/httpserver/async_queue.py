import asyncio


class AsyncQueue:
    def __init__(self):
        self.datas = []
        self.event = asyncio.Event()
        self.lock = asyncio.Lock()

    async def wait_to_ready(self):
        try:
            await asyncio.wait_for(self.event.wait(), timeout=3)
        except asyncio.TimeoutError:
            pass

    async def get_all_data(self):
        async with self.lock:
            self.event.clear()
            ans = self.datas
            self.datas = []
            return ans

    async def put(self, obj):
        async with self.lock:
            self.datas.append(obj)
            self.event.set()
        return

    async def wait_to_get_all_data(self, batch_wait_window_ms: int = 0):
        """等待队列就绪，按入队顺序取出全部数据。默认就绪后立即取出。

        batch_wait_window_ms 指定队列就绪后收集同批数据的等待窗口，单位为毫秒。
        每批只等待一次，期间不持有队列锁，新入队的数据会合入本批。后续写入不会
        重置计时，避免持续写入时迟迟无法取数。
        """
        await self.wait_to_ready()
        # wait_to_ready() 超时后也会返回，队列仍为空时跳过合并等待。
        if batch_wait_window_ms > 0 and self.event.is_set():
            await asyncio.sleep(batch_wait_window_ms / 1000)
        return await self.get_all_data()
