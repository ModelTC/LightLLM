import torch
import triton
import triton.language as tl

from lightllm.common.basemodel.triton_kernel.embedding import embedding, embedding_kernel


def gather_dense(ids, weight, start, end, out) -> None:
    if weight.device.type != "cpu":
        embedding(ids, weight, start, end, out)
        return

    # Host reads use one program per row to expose enough parallelism.
    embedding_kernel[(ids.numel(),)](
        weight,
        ids,
        out,
        start,
        end,
        weight.stride(0),
        out.stride(0),
        ids.numel(),
        weight.shape[1],
        triton.next_power_of_2(weight.shape[1]),
        1,
        1,
        num_warps=1,
        num_stages=1,
    )


def gather_mxfp8(ids, weight, scale, start, end, out) -> None:
    _lookup_mxfp8_embedding_shard[(ids.numel(),)](
        ids,
        weight,
        scale.view(torch.uint8),
        out,
        out.stride(0),
        start,
        end,
        weight.shape[1],
        triton.next_power_of_2(weight.shape[1]),
    )


@triton.jit
def _lookup_mxfp8_embedding_shard(
    embedding_row_ids,
    fp8_weights,
    e8m0_scale_exponents,
    output_embeddings,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    SHARD_ROW_START: tl.constexpr,
    SHARD_ROW_END: tl.constexpr,
    EMBEDDING_DIM: tl.constexpr,
    BLOCK_EMBEDDING: tl.constexpr,
):
    output_row = tl.program_id(0)
    embedding_row_id = tl.load(embedding_row_ids + output_row)
    row_in_shard = (embedding_row_id >= SHARD_ROW_START) & (embedding_row_id < SHARD_ROW_END)
    shard_row = embedding_row_id - SHARD_ROW_START
    column = tl.arange(0, BLOCK_EMBEDDING)
    valid_column = column < EMBEDDING_DIM
    fp8_value = tl.load(fp8_weights + shard_row * EMBEDDING_DIM + column, row_in_shard & valid_column, 0.0).to(
        tl.float32
    )
    # Each E8M0 scale covers 32 consecutive embedding values.
    scale_exponent = tl.load(
        e8m0_scale_exponents + shard_row * (EMBEDDING_DIM // 32) + column // 32,
        row_in_shard & valid_column,
        0,
    ).to(tl.uint32)
    scale = (scale_exponent << 23).to(tl.float32, bitcast=True)
    tl.store(output_embeddings + output_row * OUTPUT_ROW_STRIDE + column, fp8_value * scale, valid_column)
