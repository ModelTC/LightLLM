import torch

import triton
import triton.language as tl


@triton.jit
def _offload_embed_tensor_to_cache(
    embed_tensor_ptr,
    gpu_stride0,
    gpu_stride1,
    gpu_stride2,
    cache_tensor_ptr,
    cpu_stride0,
    cpu_stride1,
    cpu_stride2,
    cache_token_num,
    start_index_in_cache,
    source_layer_num: tl.constexpr,
    cache_layer_num: tl.constexpr,
    hidden_size,
    BLOCK: tl.constexpr,
):
    token_index = tl.program_id(0).to(tl.int64)
    dest_index = (start_index_in_cache + token_index).to(tl.int64)
    if (dest_index < 0) or (dest_index >= cache_token_num):
        return

    g_s0 = tl.cast(gpu_stride0, tl.int64)
    g_s1 = tl.cast(gpu_stride1, tl.int64)
    g_s2 = tl.cast(gpu_stride2, tl.int64)
    c_s0 = tl.cast(cpu_stride0, tl.int64)
    c_s1 = tl.cast(cpu_stride1, tl.int64)
    c_s2 = tl.cast(cpu_stride2, tl.int64)

    # Qwen3-VL/Omni 的 embed cache 为 [token, layer, H]，layer=4：
    # cache[:, 0, :] 为主 embedding，cache[:, 1:4, :] 为 vision deepstack。
    # 音频只有主 embedding（source_layer_num=1），embedding 阶段只读
    # cache[:, 0, :]，本身不受影响；但 transformer 里 apply_deepstack 会对
    # images+audios 的 cache 位置统一叠加 cache[:, 1:4, :]。若 slot 曾被图像
    # 占用，只覆盖第 0 层会留下旧 deepstack，音频 token 就会被错误叠加。
    # 因此按 cache_layer_num 写满：有效源层正常拷贝，超出 source 的层用 0 填充。
    for layer_index in range(cache_layer_num):
        layer_mask = layer_index < source_layer_num
        for block_index in range(tl.cdiv(hidden_size, BLOCK)):
            off = (block_index * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
            mask = off < hidden_size
            gpu_data = tl.load(
                embed_tensor_ptr + token_index * g_s0 + layer_index * g_s1 + off * g_s2,
                mask=mask & layer_mask,
                other=0.0,
            )
            tl.store(
                cache_tensor_ptr + dest_index * c_s0 + layer_index * c_s1 + off * c_s2,
                gpu_data,
                mask=mask,
            )

    return


@torch.no_grad()
def offload_embed_tensor_to_cache(
    embed_tensor: torch.Tensor,
    cache_tensor: torch.Tensor,
    start_index_in_cache: int,
):
    assert embed_tensor.ndim in (
        2,
        3,
    ), f"embed_tensor must be 2D or 3D, got {embed_tensor.shape}"
    assert cache_tensor.ndim in (
        2,
        3,
    ), f"cache_tensor must be 2D or 3D, got {cache_tensor.shape}"
    if embed_tensor.ndim == 2:
        embed_tensor = embed_tensor.unsqueeze(1)
    if cache_tensor.ndim == 2:
        cache_tensor = cache_tensor.unsqueeze(1)

    token_num = embed_tensor.shape[0]
    assert 0 <= start_index_in_cache and start_index_in_cache + token_num <= cache_tensor.shape[0], (
        f"start_index_in_cache ({start_index_in_cache}) + token_num ({token_num}) "
        f"out of range for cache rows ({cache_tensor.shape[0]})"
    )
    assert (
        embed_tensor.shape[2] == cache_tensor.shape[2]
    ), f"embed hidden_size ({embed_tensor.shape[2]}) != cache hidden_size ({cache_tensor.shape[2]})"
    assert (
        embed_tensor.shape[1] <= cache_tensor.shape[1]
    ), f"embed layers ({embed_tensor.shape[1]}) > cache layers ({cache_tensor.shape[1]})"
    if embed_tensor.numel() == 0 or cache_tensor.numel() == 0:
        return

    grid = (token_num,)

    _offload_embed_tensor_to_cache[grid](
        embed_tensor_ptr=embed_tensor,
        gpu_stride0=embed_tensor.stride(0),
        gpu_stride1=embed_tensor.stride(1),
        gpu_stride2=embed_tensor.stride(2),
        cache_tensor_ptr=cache_tensor,
        cpu_stride0=cache_tensor.stride(0),
        cpu_stride1=cache_tensor.stride(1),
        cpu_stride2=cache_tensor.stride(2),
        cache_token_num=cache_tensor.shape[0],
        start_index_in_cache=start_index_in_cache,
        # 音频 source=1、vision+deepstack cache=4；kernel 将多出的层写 0。
        source_layer_num=embed_tensor.shape[1],
        cache_layer_num=cache_tensor.shape[1],
        hidden_size=embed_tensor.shape[2],
        BLOCK=256,
        num_warps=4,
        num_stages=1,
    )
    return
