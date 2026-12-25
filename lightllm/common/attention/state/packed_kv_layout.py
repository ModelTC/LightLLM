"""Byte geometry for a shared KV vector with a separately stored BF16 RoPE tail."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PackedKVLayout:
    # 单行未编码共享 KV 的总通道数（含末尾 RoPE 通道），单位为元素数，由 SWA/压缩状态与 CxSWA 后端消费。
    kv_dim: int
    # 末尾保留 BF16 精度的 RoPE 通道数，必须满足 0 <= rope_dim < kv_dim，由量化写入与反量化读取算子消费。
    rope_dim: int
    # 非 RoPE 通道的量化编码与分组方案，仅允许 "fp8_group64_e8m0" 或 "nvfp4_block16"，决定数据/scale 字节布局。
    format: str = "fp8_group64_e8m0"

    def __post_init__(self) -> None:
        assert self.format in ("fp8_group64_e8m0", "nvfp4_block16")
        assert self.kv_dim > self.rope_dim >= 0
        assert (self.kv_dim - self.rope_dim) % self.quant_group_size == 0

    @staticmethod
    def check_nvfp4_dimensions(kv_dim: int, rope_dim: int) -> None:
        # The V4 fused query and SWA writers share this fixed geometry.
        if (kv_dim, rope_dim) != (512, 64):
            raise ValueError("V4 NVFP4 requires 512 KV channels including 64 RoPE channels")

    @property
    def quant_group_size(self) -> int:
        return 16 if self.format == "nvfp4_block16" else 64

    @property
    def data_bytes(self) -> int:
        nope = self.kv_dim - self.rope_dim
        return (nope // 2 if self.format == "nvfp4_block16" else nope) + self.rope_dim * 2

    @property
    def scale_bytes(self) -> int:
        groups = (self.kv_dim - self.rope_dim) // self.quant_group_size
        return (groups + 7) // 8 * 8

    @property
    def entry_bytes(self) -> int:
        return self.data_bytes + self.scale_bytes

    @property
    def alignment_bytes(self) -> int:
        # Native FP8 FlashMLA requires a whole data-row stride. The NVFP4
        # consumer accepts byte strides, so retain only vector alignment.
        return 16 if self.format == "nvfp4_block16" else self.data_bytes

    def packed_bytes(self, tokens: int) -> int:
        alignment = self.alignment_bytes
        return (tokens * self.entry_bytes + alignment - 1) // alignment * alignment
