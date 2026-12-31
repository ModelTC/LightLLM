from __future__ import annotations

from .interface import CoreInterface, CpuCacheInterface, DpCopyInterface, PdInterface


class FullAttentionState(CoreInterface, CpuCacheInterface, DpCopyInterface, PdInterface):
    """单种 full-attention 存储方案的数据接口，不分配 token 索引或维护请求映射。

    调用方须将 token 索引张量放在对应存储所在的加速设备上，读写 CPU 页时也遵循此约定。
    State 不转换设备、dtype 或连续布局，int32/int64 由具体算子支持，DP 目标索引须为 int64。
    """
