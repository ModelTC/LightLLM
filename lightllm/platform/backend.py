"""硬件平台底层抽象（Layer-0 基础设施）。

本模块按自顶向下顺序定义 LightLLM 适配不同加速器（CUDA、MUSA、Ascend 等）的最小核心契约：
- ``HardwareBackend``：组合单个平台的 runtime、graph 与 capabilities 的顶层门面对象；
- ``HardwareBackendRuntime``：设备管理、流/事件同步与分布式进程组初始化抽象；
- ``HardwareBackendGraph``：设备图（CUDAGraph / NPUGraph 等）捕获与回放抽象；
- ``DeviceCapabilities``：不可变的硬件能力画像，替代分散在各处的卡型/架构字符串硬编码判断；
- 底层设备类型与跨硬件 ``Protocol`` 契约（``DeviceLike``、``DeviceProperties``、``DeviceStream``、
  ``DeviceEvent``、``DeviceGraph``）。

设计约束：本模块属于最底层基础设施，禁止导入 ``lightllm.models`` 或 ``lightllm.server``。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, ContextManager, Optional, Protocol, Union

import torch
import torch.distributed as dist


# --- 顶层门面 ---
class HardwareBackend(ABC):
    """单个硬件平台的聚合后端抽象基类。

    设计初衷：对外提供统一入口 ``backend.runtime``、``backend.graph`` 与 ``backend.capabilities``，
    避免调用方同时感知多个分散的平台子对象；每个具体子类声明不可变类变量 ``platform_name``、
    ``runtime_cls``、``graph_cls`` 并实现 ``_detect_capabilities``，由基类统一构造 ``runtime``/``graph``，
    并在首次访问 ``capabilities`` 时延迟探测与缓存（避免构造期提前触发设备/驱动查询）。
    """

    platform_name: ClassVar[str]
    runtime_cls: ClassVar[type[HardwareBackendRuntime]]
    graph_cls: ClassVar[type[HardwareBackendGraph]]

    def __init__(self) -> None:
        self._runtime: HardwareBackendRuntime = self.runtime_cls()
        self._graph: HardwareBackendGraph = self.graph_cls()
        self._capabilities: Optional[DeviceCapabilities] = None

    @property
    def name(self) -> str:
        """返回当前后端对应的平台注册名（与 ``--hardware_platform`` 一致）。"""
        return self.platform_name

    @property
    def runtime(self) -> HardwareBackendRuntime:
        """返回当前平台的设备运行时适配器。"""
        return self._runtime

    @property
    def graph(self) -> HardwareBackendGraph:
        """返回当前平台的设备图捕获/回放适配器。"""
        return self._graph

    @property
    def capabilities(self) -> DeviceCapabilities:
        """返回当前平台的只读硬件能力画像（首次访问时按需探测并缓存）。"""
        if self._capabilities is None:
            self._capabilities = self._detect_capabilities(runtime=self._runtime)
        return self._capabilities

    @abstractmethod
    def _detect_capabilities(self, runtime: HardwareBackendRuntime) -> DeviceCapabilities:
        """按当前硬件运行时探测只读能力画像（由 ``capabilities`` 属性首次访问时延迟调用）。"""


# --- 核心子系统抽象与能力画像 ---
class HardwareBackendRuntime(ABC):
    """硬件运行时抽象基类。

    设计初衷：封装所有与设备上下文、显存查询、流/事件同步及分布式建组相关的底层调用，
    让 LightLLM 的推理框架与分布式工具层可以脱离 ``torch.cuda.*`` 硬编码，平滑扩展到
    NPU、MUSA、ROCm 等多硬件后端。
    """

    # --- 平台标识与分布式通信 ---
    @property
    @abstractmethod
    def device_type(self) -> str:
        """返回该硬件在 PyTorch 中注册的设备类型名（如 ``"cuda"``、``"npu"``、``"musa"``）。"""

    @property
    @abstractmethod
    def dist_backend(self) -> str:
        """返回该硬件默认的 ``torch.distributed`` 通信后端名（如 ``"nccl"``、``"hccl"``、``"mccl"``）。"""

    @property
    @abstractmethod
    def visible_devices_env(self) -> str:
        """返回控制可见设备的环境变量名（如 ``"CUDA_VISIBLE_DEVICES"``、``"ASCEND_RT_VISIBLE_DEVICES"``）。"""

    def dist_init_kwargs(self, target_device: torch.device) -> dict[str, Any]:
        """返回传递给 ``torch.distributed.init_process_group`` 的平台专属附加参数。

        设计初衷：``init_process_group`` 采用模板方法统一处理设备切换与基础参数，而不同硬件的
        通信库在建组时可能存在差异化要求（例如部分 HCCL / 定制通信后端需要传入 ``pg_options``
        或显式绑定 ``device_id``）。子类覆写本钩子即可注入这些差异参数，无需复制整个建组流程。

        默认返回空字典：在 CUDA/NCCL 路径下故意不显式传 ``device_id``，避免触发 PyTorch 的
        device-bound split 优化，从而保证 RL 权重更新等场景下外部 rank 动态建组通信正常。
        """
        return {}

    def init_process_group(
        self,
        *,
        host: str,
        port: int,
        rank: int,
        world_size: int,
        device_id: int,
    ) -> None:
        """按当前硬件平台的通信后端完成设备绑定并初始化默认分布式进程组。

        设计初衷：将“先切换当前设备、再按平台通信后端建组、并合入平台附加参数”的标准流程收敛到
        基类，减少各硬件后端与调用方的重复模板代码；若某平台需要完全不同的建组逻辑，可直接覆写。

        Args:
            host: TCPStore 协调节点地址。
            port: TCPStore 协调端口。
            rank: 当前进程全局 rank 编号。
            world_size: 进程组总进程数。
            device_id: 当前进程需要绑定的本机设备索引。
        """
        target_device: torch.device = self.target_device(device_id=device_id)
        self.set_device(device=target_device)

        kwargs: dict[str, Any] = {
            "backend": self.dist_backend,
            "init_method": f"tcp://{host}:{port}",
            "rank": rank,
            "world_size": world_size,
        }
        kwargs.update(self.dist_init_kwargs(target_device))
        dist.init_process_group(**kwargs)

    # --- 设备探测与上下文管理 ---
    @abstractmethod
    def is_available(self) -> bool:
        """按需探测当前进程中该硬件驱动与运行时是否可用。"""

    @abstractmethod
    def device_count(self) -> int:
        """返回当前进程可见的物理加速器数量。"""

    @abstractmethod
    def current_device(self) -> int:
        """返回当前线程绑定的默认设备索引（``int`` 序号，而非 ``torch.device``；对应 ``torch.cuda.current_device()``）。"""

    @abstractmethod
    def set_device(self, device: DeviceLike) -> None:
        """将当前线程的默认计算设备切换到指定卡。"""

    @abstractmethod
    def device_context(self, device: DeviceLike) -> ContextManager[None]:
        """返回临时切换当前设备的上下文管理器，退出后自动恢复原设备（对应 ``torch.cuda.device``）。"""

    def target_device(self, device_id: Optional[int] = None) -> torch.device:
        """构造归属当前平台的 ``torch.device`` 对象；``device_id`` 为 ``None`` 时取当前活动卡号。"""
        if device_id is None:
            device_id = self.current_device()
        return torch.device(self.device_type, device_id)

    def is_on_device(self, tensor: torch.Tensor) -> bool:
        """判断张量是否位于当前硬件平台上（替代硬编码 ``tensor.is_cuda``）。"""
        return tensor.device.type == self.device_type

    def to_device(
        self,
        tensor: torch.Tensor,
        device_id: Optional[int] = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """将张量搬运至当前硬件平台的指定设备（替代硬编码 ``tensor.cuda(...)``）。

        Args:
            tensor: 待搬运张量。
            device_id: 目标卡号；为 ``None`` 时搬运至当前活动设备。
            non_blocking: 若源张量位于锁页主机内存，是否启用异步拷贝。

        Returns:
            位于目标设备上的张量。
        """
        target: torch.device = self.target_device(device_id=device_id)
        return tensor.to(device=target, non_blocking=non_blocking)

    @abstractmethod
    def get_device_name(self, device_id: Optional[int] = None) -> str:
        """返回指定设备的型号名称字符串（如 ``"NVIDIA H200"``），用于日志与能力探测。"""

    @abstractmethod
    def get_device_properties(self, device: DeviceLike) -> DeviceProperties:
        """返回底层运行时提供的设备属性对象（用于查询设备名、总显存等硬件信息）。"""

    # --- 显存与锁页主机内存 ---
    @abstractmethod
    def mem_get_info(self, device: DeviceLike) -> tuple[int, int]:
        """返回指定设备的 ``(free_bytes, total_bytes)`` 显存字节数，供 KV cache 容量估算使用。"""

    @abstractmethod
    def memory_allocated(self, device: Optional[DeviceLike] = None) -> int:
        """返回指定设备（或当前设备）已分配的显存字节数，供容量测算与显存统计使用。"""

    @abstractmethod
    def memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        """返回指定设备（或当前设备）缓存分配器已预留的显存字节数。"""

    @abstractmethod
    def max_memory_reserved(self, device: Optional[DeviceLike] = None) -> int:
        """返回指定设备（或当前设备）自上次重置以来的峰值预留显存字节数。"""

    @abstractmethod
    def reset_peak_memory_stats(self, device: Optional[DeviceLike] = None) -> None:
        """重置指定设备（或当前设备）的峰值显存统计信息。"""

    @abstractmethod
    def empty_cache(self) -> None:
        """释放当前平台缓存分配器中未占用的空闲显存块。"""

    def ipc_collect(self) -> None:
        """回收已关闭的跨进程设备 IPC 共享显存块；不支持跨进程显存回收的平台默认空操作。"""
        return None

    def register_host_memory(self, address: int, size_bytes: int) -> None:
        """将已分配的 CPU 主机内存区间 ``[address, address + size_bytes)`` 注册为设备锁页内存。

        设计初衷：供 CPU KV Cache、bounded attention 页池、Engram 主机存储等场景锁定既有主机
        内存以支持异步 DMA / UVA 访问；并非所有硬件均支持原地注册任意主机内存，默认抛
        ``NotImplementedError``，由支持该能力的平台子类覆写。

        Args:
            address: 主机内存起始虚拟地址（正整数指针值）。
            size_bytes: 待注册区间长度（单位：字节，正整数）。

        Raises:
            NotImplementedError: 当前硬件平台尚未实现主机内存原地锁页注册。
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support register_host_memory.")

    def unregister_host_memory(self, address: int) -> None:
        """按注册时的起始地址注销对应的锁页主机内存区域。

        设计初衷：与 ``register_host_memory`` 配对使用，用于释放锁页内存或注册失败时回滚；
        默认抛 ``NotImplementedError``，由支持锁页主机内存注册的平台子类覆写。

        Args:
            address: 调用 ``register_host_memory`` 时传入的起始主机虚拟地址。

        Raises:
            NotImplementedError: 当前硬件平台尚未实现主机内存注销。
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support unregister_host_memory.")

    def get_host_device_pointer(self, address: int) -> int:
        """返回已注册锁页主机内存地址对应的设备侧可访问指针。

        设计初衷：供 CPU KV Cache（如 ``/dev/shm`` 共享内存）等需在设备核函数中按设备指针访问已锁页
        主机内存的场景使用；在非 UVA 或主机/设备地址空间分离的硬件上，设备侧指针可能与主机地址不同。
        默认抛 ``NotImplementedError``，由支持该能力的平台子类覆写。

        Args:
            address: 已通过 ``register_host_memory`` 注册的主机虚拟地址。

        Returns:
            设备核函数可直接寻址的整型指针值。

        Raises:
            NotImplementedError: 当前硬件平台尚未实现主机内存设备侧指针查询。
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support get_host_device_pointer.")

    # --- 流、事件与同步 ---
    @abstractmethod
    def create_stream(self, **kwargs: Any) -> DeviceStream:
        """创建一条新的设备异步执行流（用于计算/通信/拷贝重叠）。"""

    @abstractmethod
    def stream(self, stream: Optional[DeviceStream]) -> ContextManager[None]:
        """返回切换当前执行流的上下文管理器，对应 ``torch.cuda.stream`` 等接口。"""

    @abstractmethod
    def current_stream(self, device_id: Optional[int] = None) -> DeviceStream:
        """返回指定设备上当前正在使用的执行流对象。"""

    @abstractmethod
    def create_event(self, **kwargs: Any) -> DeviceEvent:
        """创建设备事件对象，用于跨流同步或耗时统计。"""

    @abstractmethod
    def synchronize(self, device: Optional[DeviceLike] = None) -> None:
        """阻塞等待指定设备（或当前设备）上的全部已提交任务执行完成。"""

    # --- 随机数状态 ---
    @abstractmethod
    def manual_seed_all(self, seed: int) -> None:
        """为当前平台下所有可见设备统一设置随机数种子，保证采样可复现。"""

    # --- 内部辅助方法 ---
    def _parse(self, device: Optional[DeviceLike]) -> Optional[torch.device]:
        """将 ``None`` / ``int`` / ``str`` / ``torch.device`` 统一规范为带索引的本平台 ``torch.device``。

        设计初衷：``None`` 原样透传给底层默认设备语义，同时拦截 ``bool`` 误传（Python 中 ``bool`` 是 ``int`` 子类）
        及跨平台设备类型混用，让子类实现 ``mem_get_info`` / ``set_device`` / ``synchronize`` 等接口时无需重复编写入参校验。
        """
        if device is None:
            return None
        if isinstance(device, bool):
            raise TypeError(f"Invalid device: {device}")
        if isinstance(device, torch.device):
            _device = device
        elif isinstance(device, int):
            _device = torch.device(self.device_type, device)
        elif isinstance(device, str):
            _device = torch.device(device)
        else:
            raise TypeError(f"Invalid device: {device}")

        if _device.type != self.device_type:
            raise ValueError(f"Expected device type {self.device_type!r}, got {_device.type!r} ({_device})")

        if _device.index is None:
            _device = torch.device(self.device_type, self.current_device())

        return _device


class HardwareBackendGraph(ABC):
    """设备图（如 CUDAGraph / NPUGraph）捕获与回放抽象基类。

    设计初衷：将推理 decode/prefill 图捕获生命周期与 ``HardwareBackendRuntime`` 解耦，
    便于不同硬件按各自图 API（捕获上下文、内存池句柄、捕获态探测）独立实现。
    """

    @abstractmethod
    def create_graph(self) -> DeviceGraph:
        """创建一个新的空白设备图对象。"""

    @abstractmethod
    def graph(
        self,
        graph_obj: DeviceGraph,
        pool: Optional[object] = None,
        stream: Optional[DeviceStream] = None,
    ) -> ContextManager[None]:
        """返回进入设备图捕获模式的上下文管理器。

        Args:
            graph_obj: 由 ``create_graph()`` 创建的目标设备图实例。
            pool: 可选的图内存池句柄（由 ``graph_pool_handle()`` 返回），用于多图共享显存池。
            stream: 可选的捕获执行流；为 ``None`` 时由底层运行时创建或选用默认捕获流。

        Returns:
            用于 ``with`` 语句包裹捕获区间的上下文管理器。
        """

    def replay_graph(self, graph_obj: DeviceGraph) -> None:
        """回放已捕获的设备图；默认直接调用 ``graph_obj.replay()``，特殊平台可覆写。"""
        graph_obj.replay()

    @abstractmethod
    def graph_pool_handle(self) -> object:
        """申请一个新的图内存池不透明句柄，供不同 batch size 的多张设备图复用同一块显存池。"""

    @abstractmethod
    def is_capturing(self) -> bool:
        """判断当前流是否正处于设备图捕获过程中（例如决定是否跳过动态同步或主机读写）。"""


@dataclass(frozen=True)
class DeviceCapabilities:
    """当前硬件平台的能力画像（只读）。

    设计初衷：将“是否支持 FP8 / TMA / NVFP4 / 设备图”等能力判断统一收敛到后端延迟探测并缓存，
    避免上层模型与算子通过 ``if hardware_platform == "cuda"`` 或卡名字符串散落判断。
    """

    # 当前硬件是否支持 BF16 计算，由模型权重加载与精度检查消费
    supports_bf16: bool
    # 当前硬件是否支持 FP8 矩阵/KV 量化计算，由量化与注意力选择路径消费
    supports_fp8: bool
    # 当前硬件是否支持 NVFP4 量化计算，由 NVFP4 算子与注意力后端选择消费
    supports_nvfp4: bool
    # 当前硬件是否支持 TMA 异步张量搬运，由 Hopper+ Triton/CUDA 算子消费
    supports_tma: bool
    # 当前硬件是否支持设备图捕获与回放（如 CUDAGraph / NPUGraph），由推理后端消费
    supports_graph: bool
    # 当前硬件是否支持将已有主机内存原地注册为设备锁页内存（如 cudaHostRegister / musaHostRegister）
    supports_host_memory_register: bool = False
    # 该平台默认的 PD 分离 KV 传输模式（例如 "nccl" / "nixl" / "hccl"），由 PD 启动配置消费
    default_pd_trans_mode: str = "nccl"


# --- 底层设备类型与跨硬件协议 ---
DeviceLike = Union[int, str, torch.device]


class DeviceProperties(Protocol):
    """跨硬件设备属性对象的最小只读契约（如 ``torch.cuda.get_device_properties`` 返回值）。"""

    @property
    def name(self) -> str:
        """设备型号名称字符串。"""

    @property
    def total_memory(self) -> int:
        """设备总显存容量（单位：字节）。"""


class DeviceStream(Protocol):
    """跨硬件异步执行流对象的最小契约（如 ``torch.cuda.Stream`` / ``torch.npu.Stream``）。"""

    @property
    def device(self) -> torch.device:
        """返回该流绑定的目标设备对象。"""

    def synchronize(self) -> None:
        """等待该流上已提交的全部任务执行完毕。"""

    def wait_stream(self, stream: Any) -> None:
        """令当前流等待另一条流上已提交的任务完成。"""

    def wait_event(self, event: Any) -> None:
        """令当前流等待指定事件完成。"""

    def record_event(self, event: Any = None) -> DeviceEvent:
        """在当前流中记录事件并返回该事件对象。"""

    def query(self) -> bool:
        """非阻塞查询当前流上已提交任务是否全部完成。"""


class DeviceEvent(Protocol):
    """跨硬件设备事件对象的最小契约（如 ``torch.cuda.Event`` / ``torch.npu.Event``）。"""

    def record(self, stream: Any = None) -> None:
        """在指定流（或当前流）中记录该事件。"""

    def wait(self, stream: Any = None) -> None:
        """令指定流（或当前流）等待该事件。"""

    def synchronize(self) -> None:
        """阻塞主机线程直至该事件完成。"""

    def elapsed_time(self, end_event: Any) -> float:
        """返回从本事件到 ``end_event`` 之间的耗时（单位：毫秒）。"""

    def query(self) -> bool:
        """非阻塞查询该事件是否已完成。"""


class DeviceGraph(Protocol):
    """跨硬件设备图对象的最小契约（如 ``torch.cuda.CUDAGraph`` / ``torch.npu.NPUGraph``）。"""

    def replay(self) -> None:
        """回放已捕获的设备图。"""

    def reset(self) -> None:
        """释放当前设备图持有的底层图资源。"""
