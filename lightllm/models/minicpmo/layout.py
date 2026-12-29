from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ImageLayout:
    # 缩略图在语言模型中的网格高度和宽度，单位为视觉 token。分词器和视觉编码器共用。
    thumbnail: tuple[int, int]
    # 图像切片的行数、列数。无需切片时两者均为零。
    grid: tuple[int, int]
    # 一个切片经过视觉编码器和降采样后的高和宽，单位为 token，未切片时为零。
    tile: tuple[int, int]

    @classmethod
    def from_image(cls, width: int, height: int, config: dict) -> "ImageLayout":
        scale = config["scale_resolution"]
        patch = config["patch_size"] * 4
        limit = config["max_slice_nums"]
        thumb = _resized_grid(width=width, height=height, scale=scale, patch=patch)
        count = min(math.ceil(width * height / scale**2), limit)
        if count <= 1:
            return cls(thumbnail=thumb, grid=(0, 0), tile=(0, 0))
        # Enumerate candidate grids in the processor's tie-breaking order, then preserve the source aspect ratio.
        choices = [
            (n // cols, cols)
            for n in (count - 1, count, count + 1)
            if 1 < n <= limit
            for cols in range(1, n + 1)
            if n % cols == 0
        ]
        ratio = math.log(width / height)
        rows, cols = min(choices, key=lambda pair: abs(ratio - math.log(pair[1] / pair[0])))
        tile = _resized_grid(
            width=max(1, round(width / cols)), height=max(1, round(height / rows)), scale=scale, patch=patch
        )
        return cls(thumbnail=thumb, grid=(rows, cols), tile=tile)

    @property
    def tokens(self) -> int:
        return math.prod(self.thumbnail) + math.prod(self.grid) * math.prod(self.tile)

    @property
    def delta(self) -> int:
        rows, cols = self.grid
        canvas = (rows * self.tile[0], cols * self.tile[1]) if rows else self.thumbnail
        boundaries = 2 + 2 * rows * cols + max(0, rows - 1)
        return max(canvas) + 1 - (self.tokens + boundaries)


def _resized_grid(width: int, height: int, scale: int, patch: int) -> tuple[int, int]:
    ratio = width / height
    h = int(scale / math.sqrt(ratio))
    w = int(h * ratio)
    return max(1, round(h / patch)), max(1, round(w / patch))
