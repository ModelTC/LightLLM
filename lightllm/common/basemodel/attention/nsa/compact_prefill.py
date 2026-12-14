"""Transient BF16 view of V4.1 FP8 pages shared by an encoder layer group."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(cache, pages, output, stride: tl.constexpr, PAGE: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    page = tl.load(pages + pid // (PAGE // ROWS)).to(tl.int64)
    base = cache + page * stride
    row = pid % (PAGE // ROWS) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 512)
    # The packed layout stores 448 FP8 values and 64 BF16 RoPE values per row.
    # Seven E8M0 scales plus a padding byte per row follow the page's data.
    addr = base + row[:, None] * 576
    x = tl.load(addr.to(tl.pointer_type(tl.float8e4nv)) + col[None, :], col[None, :] < 448, 0.0).to(tl.float32)
    expo = tl.load(base + PAGE * 576 + row[:, None] * 8 + col[None, :] // 64).to(tl.uint32)
    scale = (expo << 23).to(tl.float32, bitcast=True)
    rope = tl.load((addr + 448).to(tl.pointer_type(tl.bfloat16)) + col[None, :] - 448, col[None, :] >= 448, 0.0)
    value = tl.where(col[None, :] < 448, x * scale, rope.to(tl.float32))
    tl.store(output + pid * ROWS * 512 + tl.arange(0, ROWS)[:, None] * 512 + col[None, :], value)


def unpack_pages(cache, pages, output):
    if pages.numel():
        _unpack[(pages.numel() * (cache.shape[1] // 8),)](
            cache, pages, output, cache.stride(0), cache.shape[1], 8, num_warps=4
        )


def _active_slots(indices, lengths, capacity):
    col = torch.arange(indices.shape[-1], device=indices.device)
    valid = (col < lengths[:, None, None]) & (indices >= 0) & (indices < capacity)
    return torch.where(valid, indices, -1)


class CompactPrefill:
    def __init__(self, swa, extra, meta, pages, slots):
        self.source = extra.data_ptr()
        self.selection = meta["extra_indices"]
        self.swa_pages = torch.arange(swa.shape[0], device=swa.device)
        self.swa_rows = swa.shape[0] * 128
        self.kv = torch.empty((self.swa_rows + pages.numel() * 64, 1, 512), device=swa.device, dtype=torch.bfloat16)
        unpack_pages(extra, pages, self.kv[self.swa_rows :])
        local = _active_slots(meta["swa_indices"], meta["swa_lengths"], self.swa_rows)
        self.indices = torch.cat((local, slots), dim=-1)

    @classmethod
    def prepare(cls, swa, extra, meta):
        slots = _active_slots(meta["extra_indices"], meta["extra_lengths"], extra.shape[0] * 64)
        page_ids = slots.clamp_min(0) // 64
        used = torch.zeros(extra.shape[0], device=extra.device, dtype=torch.bool)
        used.index_fill_(0, page_ids.flatten().long(), True)
        # One host sync per KV source. Bound the BF16 scratch allocation to 1 GiB.
        pages = used.nonzero().flatten()
        if pages.numel() * 64 + swa.shape[0] * 128 > 1048576:
            return None
        offsets = (used.cumsum(0, dtype=torch.int32) - 1) * 64 + swa.shape[0] * 128
        remapped = torch.where(slots >= 0, offsets[page_ids] + (slots & 63), -1)
        return cls(swa, extra, meta, pages, remapped)
