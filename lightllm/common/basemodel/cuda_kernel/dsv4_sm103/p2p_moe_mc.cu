#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template <int W>
struct SigPtrs {
    uint64_t p[W];
};

__device__ __forceinline__ void sys_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t sys_load_acquire_u32(uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void gpu_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t gpu_load_acquire_u32(uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void fence_acquire_sys() {
    asm volatile("fence.acquire.sys;" ::: "memory");
}

__device__ __forceinline__ void multimem_st_v4_f32(void* mc_ptr, uint4 val) {
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(mc_ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ void multimem_st_b32(void* mc_ptr, uint32_t val) {
    asm volatile("multimem.st.relaxed.sys.global.b32 [%0], %1;" :: "l"(mc_ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint4 multimem_ld_reduce_add_bf16x8(const void* mc_ptr) {
    uint4 out;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(mc_ptr) : "memory");
    return out;
}

// Pre-quantized NVLS Multicast AG Push (supports W=4, 8 and arbitrary topk & row_offset)
template <typename IdxT, int W>
__global__ void p2p_mc_ag_push_kernel(
    const uint8_t* __restrict__ x_local,       // [M, 5120]
    const uint8_t* __restrict__ sf_local,      // [M, 160]
    const IdxT* __restrict__ topk_ids,         // [M, topk] int32 or int64
    const float* __restrict__ topk_weights,    // [M, topk] float32
    int M, int topk, int rank, int64_t row_offset,
    uint64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    SigPtrs<W> sigs,
    uint32_t* local_counter, uint32_t* epoch_ptr)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    uint32_t epoch = *epoch_ptr;

    int total_x_vec = M * 320;
    int64_t x_dst_off = row_offset * 5120;
    const uint4* x_src = reinterpret_cast<const uint4*>(x_local);
    uint8_t* x_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + x_dst_off);
    int i = tid;
    int stride4 = stride * 4;
    for (; i + stride * 3 < total_x_vec; i += stride4) {
        uint4 v0 = x_src[i];
        uint4 v1 = x_src[i + stride];
        uint4 v2 = x_src[i + stride * 2];
        uint4 v3 = x_src[i + stride * 3];
        multimem_st_v4_f32(x_mc_dst + (int64_t)i * 16, v0);
        multimem_st_v4_f32(x_mc_dst + (int64_t)(i + stride) * 16, v1);
        multimem_st_v4_f32(x_mc_dst + (int64_t)(i + stride * 2) * 16, v2);
        multimem_st_v4_f32(x_mc_dst + (int64_t)(i + stride * 3) * 16, v3);
    }
    for (; i < total_x_vec; i += stride) {
        multimem_st_v4_f32(x_mc_dst + (int64_t)i * 16, x_src[i]);
    }

    int total_sf_vec = M * 10;
    int64_t sf_dst_off = sf_off + row_offset * 160;
    const uint4* sf_src = reinterpret_cast<const uint4*>(sf_local);
    uint8_t* sf_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + sf_dst_off);
    for (int j = tid; j < total_sf_vec; j += stride) {
        multimem_st_v4_f32(sf_mc_dst + (int64_t)j * 16, sf_src[j]);
    }

    int total_tk = M * topk;
    int64_t tk_dst_off = topk_off + row_offset * (int64_t)topk * 4;
    uint32_t* tk_mc_dst = reinterpret_cast<uint32_t*>(mc_buf + tk_dst_off);
    for (int j = tid; j < total_tk; j += stride) {
        int64_t raw_id = static_cast<int64_t>(topk_ids[j]);
        uint32_t id = (raw_id < 0) ? static_cast<uint32_t>(j % topk) : static_cast<uint32_t>(raw_id);
        float w_val = (raw_id < 0) ? 0.0f : topk_weights[j];
        __nv_bfloat16 w_bf16 = __float2bfloat16_rn(w_val);
        uint16_t w_bits = *reinterpret_cast<uint16_t*>(&w_bf16);
        uint32_t packed = (id << 16) | static_cast<uint32_t>(w_bits);
        multimem_st_b32(tk_mc_dst + j, packed);
    }

    __threadfence_system();
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        int last = (atomicAdd(local_counter, 1u) + 1u == gridDim.x) ? 1 : 0;
        is_last = last;
        if (last) {
            *local_counter = 0u;
            *epoch_ptr = epoch + 1u;
        }
    }
    __syncthreads();
    if (is_last && threadIdx.x < W) {
        sys_store_release_u32(reinterpret_cast<uint32_t*>(sigs.p[threadIdx.x]) + rank, epoch);
        uint32_t* my_sig = reinterpret_cast<uint32_t*>(sigs.p[rank]);
        while (sys_load_acquire_u32(my_sig + threadIdx.x) < epoch) {}
    }
}

// Fused BF16->MXFP8 quantize + NVLS Multicast AG Push (supports W=4, 8 and arbitrary topk & row_offset)
template <typename IdxT, int W>
__global__ void p2p_mc_ag_quant_push_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,  // [M, 5120]
    const IdxT* __restrict__ topk_ids,         // [M, topk]
    const float* __restrict__ topk_weights,    // [M, topk]
    int M, int topk, int rank, int64_t row_offset,
    uint64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    SigPtrs<W> sigs,
    uint32_t* local_counter, uint32_t* epoch_ptr)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    uint32_t epoch = *epoch_ptr;

    int total_items = M * 640;
    int64_t x_dst_off = row_offset * 5120;
    int64_t sf_dst_off = sf_off + row_offset * 160;
    const uint4* x_src = reinterpret_cast<const uint4*>(x_bf16);
    uint8_t* x_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + x_dst_off);
    uint8_t* sf_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + sf_dst_off);

    int lane = threadIdx.x & 31;
    int total_aligned = ((total_items + 15) / 16) * 16;
    for (int i = tid; i < total_aligned; i += stride) {
        if (i < total_items) {
            uint4 raw = x_src[i];
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
            float2 f[4];
            float amax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                f[k] = __bfloat1622float2(b2[k]);
                amax = fmaxf(amax, fmaxf(fabsf(f[k].x), fabsf(f[k].y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
            amax = fmaxf(amax, 1.0e-10f);
            float sf_val = amax * (1.0f / 448.0f);
            uint32_t bits = __float_as_uint(sf_val);
            uint32_t exp = ((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u);
            exp = min(max(exp, 1u), 254u);
            float inv_sf = __uint_as_float((254u - exp) << 23);

            uint16_t p8[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a = fminf(fmaxf(f[k].x * inv_sf, -448.0f), 448.0f);
                float b = fminf(fmaxf(f[k].y * inv_sf, -448.0f), 448.0f);
                p8[k] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
            }
            uint32_t w0 = static_cast<uint32_t>(p8[0]) | (static_cast<uint32_t>(p8[1]) << 16);
            uint32_t w1 = static_cast<uint32_t>(p8[2]) | (static_cast<uint32_t>(p8[3]) << 16);
            uint32_t p_w0 = __shfl_down_sync(0xffffffff, w0, 1);
            uint32_t p_w1 = __shfl_down_sync(0xffffffff, w1, 1);
            if ((lane & 1) == 0) {
                uint4 out16 = make_uint4(w0, w1, p_w0, p_w1);
                multimem_st_v4_f32(x_mc_dst + (int64_t)i * 8, out16);
            }
            uint32_t e1 = __shfl_down_sync(0xffffffff, exp, 4);
            uint32_t e2 = __shfl_down_sync(0xffffffff, exp, 8);
            uint32_t e3 = __shfl_down_sync(0xffffffff, exp, 12);
            if ((lane & 15) == 0) {
                uint32_t packed_sf = (exp & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
                int g = i >> 2;
                multimem_st_b32(sf_mc_dst + g, packed_sf);
            }
        }
    }

    int total_tk = M * topk;
    int64_t tk_dst_off = topk_off + row_offset * (int64_t)topk * 4;
    uint32_t* tk_mc_dst = reinterpret_cast<uint32_t*>(mc_buf + tk_dst_off);
    for (int i = tid; i < total_tk; i += stride) {
        int64_t raw_id = static_cast<int64_t>(topk_ids[i]);
        uint32_t id = (raw_id < 0) ? static_cast<uint32_t>(i % topk) : static_cast<uint32_t>(raw_id);
        float w_val = (raw_id < 0) ? 0.0f : topk_weights[i];
        __nv_bfloat16 w_bf16 = __float2bfloat16_rn(w_val);
        uint16_t w_bits = *reinterpret_cast<uint16_t*>(&w_bf16);
        uint32_t packed = (id << 16) | static_cast<uint32_t>(w_bits);
        multimem_st_b32(tk_mc_dst + i, packed);
    }

    __threadfence_system();
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        int last = (atomicAdd(local_counter, 1u) + 1u == gridDim.x) ? 1 : 0;
        is_last = last;
        if (last) {
            *local_counter = 0u;
            *epoch_ptr = epoch + 1u;
        }
    }
    __syncthreads();
    if (is_last && threadIdx.x < W) {
        sys_store_release_u32(reinterpret_cast<uint32_t*>(sigs.p[threadIdx.x]) + rank, epoch);
        uint32_t* my_sig = reinterpret_cast<uint32_t*>(sigs.p[rank]);
        while (sys_load_acquire_u32(my_sig + threadIdx.x) < epoch) {}
    }
}

template <int W>
__global__ void p2p_mc_rs_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ shared,
    int M, int rank, int64_t row_offset,
    uint64_t mc_buf,
    SigPtrs<W> sigs,
    uint32_t* local_counter, uint32_t* epoch_ptr)
{
    uint32_t epoch = *epoch_ptr;
    uint32_t* my_sig = reinterpret_cast<uint32_t*>(sigs.p[rank]) + W;
    uint32_t* local_go = reinterpret_cast<uint32_t*>(sigs.p[rank]) + 32;
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        __syncthreads();
        if (threadIdx.x < W) {
            sys_store_release_u32(reinterpret_cast<uint32_t*>(sigs.p[threadIdx.x]) + W + rank, epoch);
            while (sys_load_acquire_u32(my_sig + threadIdx.x) < epoch) {}
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            gpu_store_release_u32(local_go, epoch);
        }
    } else {
        if (threadIdx.x == 0) {
            while (gpu_load_acquire_u32(local_go) < epoch) {}
            fence_acquire_sys();
        }
    }
    __syncthreads();

    int64_t row_off_bytes = row_offset * 5120 * 2;
    const uint8_t* mc_src = reinterpret_cast<const uint8_t*>(mc_buf + row_off_bytes);
    uint4* dst = reinterpret_cast<uint4*>(out);
    const uint4* sh_src = reinterpret_cast<const uint4*>(shared);

    int total_vec = M * 640;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int stride4 = stride * 4;
    int i = tid;
    if (sh_src == nullptr) {
        for (; i + stride * 3 < total_vec; i += stride4) {
            uint4 r0 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)i * 16);
            uint4 r1 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)(i + stride) * 16);
            uint4 r2 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)(i + stride * 2) * 16);
            uint4 r3 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)(i + stride * 3) * 16);
            dst[i] = r0;
            dst[i + stride] = r1;
            dst[i + stride * 2] = r2;
            dst[i + stride * 3] = r3;
        }
        for (; i < total_vec; i += stride) {
            dst[i] = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)i * 16);
        }
    } else {
        for (; i + stride * 3 < total_vec; i += stride4) {
            uint4 r0 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)i * 16);
            uint4 r1 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)(i + stride) * 16);
            uint4 r2 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)(i + stride * 2) * 16);
            uint4 r3 = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)(i + stride * 3) * 16);
            uint4 s0 = sh_src[i];
            uint4 s1 = sh_src[i + stride];
            uint4 s2 = sh_src[i + stride * 2];
            uint4 s3 = sh_src[i + stride * 3];
            uint4* ra[4] = {&r0, &r1, &r2, &r3};
            uint4* sa[4] = {&s0, &s1, &s2, &s3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                __nv_bfloat162* r = reinterpret_cast<__nv_bfloat162*>(ra[u]);
                __nv_bfloat162* s = reinterpret_cast<__nv_bfloat162*>(sa[u]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) r[k] = __hadd2(r[k], s[k]);
            }
            dst[i] = r0;
            dst[i + stride] = r1;
            dst[i + stride * 2] = r2;
            dst[i + stride * 3] = r3;
        }
        for (; i < total_vec; i += stride) {
            uint4 red = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)i * 16);
            uint4 sh  = sh_src[i];
            __nv_bfloat162* r = reinterpret_cast<__nv_bfloat162*>(&red);
            __nv_bfloat162* s = reinterpret_cast<__nv_bfloat162*>(&sh);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                r[k] = __hadd2(r[k], s[k]);
            }
            dst[i] = red;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(local_counter, 1u) + 1u == gridDim.x) {
            *local_counter = 0u;
            *epoch_ptr = epoch + 1u;
        }
    }
}

template <int W>
static inline void launch_ag_push(
    torch::Tensor x_local, torch::Tensor sf_local,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t topk, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    SigPtrs<W> sigs,
    torch::Tensor counter, torch::Tensor epoch)
{
    int threads = (M >= 512) ? 512 : 256;
    int blocks = std::min((int)((M * 320 + threads - 1) / threads), 148);
    if (blocks < 1) blocks = 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (topk_ids.scalar_type() == torch::kInt64) {
        p2p_mc_ag_push_kernel<int64_t, W><<<blocks, threads, 0, stream>>>(
            (const uint8_t*)x_local.data_ptr(), (const uint8_t*)sf_local.data_ptr(),
            (const int64_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)topk, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            sigs, (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    } else {
        p2p_mc_ag_push_kernel<int32_t, W><<<blocks, threads, 0, stream>>>(
            (const uint8_t*)x_local.data_ptr(), (const uint8_t*)sf_local.data_ptr(),
            (const int32_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)topk, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            sigs, (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    }
}

template <int W>
static inline void launch_ag_quant_push(
    torch::Tensor x_bf16,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t topk, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    SigPtrs<W> sigs,
    torch::Tensor counter, torch::Tensor epoch)
{
    int threads = (M >= 512) ? 512 : 256;
    int blocks = std::min((int)((M * 640 + threads - 1) / threads), 148);
    if (blocks < 1) blocks = 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (topk_ids.scalar_type() == torch::kInt64) {
        p2p_mc_ag_quant_push_kernel<int64_t, W><<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat16*)x_bf16.data_ptr(),
            (const int64_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)topk, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            sigs, (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    } else {
        p2p_mc_ag_quant_push_kernel<int32_t, W><<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat16*)x_bf16.data_ptr(),
            (const int32_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)topk, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            sigs, (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    }
}

template <int W>
static inline void launch_rs_bf16(
    torch::Tensor out, c10::optional<torch::Tensor> shared,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    SigPtrs<W> sigs,
    torch::Tensor counter, torch::Tensor epoch)
{
    int threads = (M >= 512) ? 512 : 256;
    int blocks = std::min((int)((M * 640 + threads - 1) / threads), 148);
    if (blocks < 1) blocks = 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* sh_ptr = (shared.has_value() && shared.value().defined())
        ? (const __nv_bfloat16*)shared.value().data_ptr()
        : nullptr;
    p2p_mc_rs_bf16_kernel<W><<<blocks, threads, 0, stream>>>(
        (__nv_bfloat16*)out.data_ptr(), sh_ptr,
        (int)M, (int)rank, row_offset, (uint64_t)mc_buf,
        sigs, (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
}

// --- World=4 entrypoints (backwards compatible) ---
void p2p_mc_ag_push_off(
    torch::Tensor x_local, torch::Tensor sf_local,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    SigPtrs<4> sigs{{(uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3}};
    launch_ag_push<4>(x_local, sf_local, topk_ids, topk_weights, M, topk_ids.size(1), rank, row_offset, mc_buf, sf_off, topk_off, sigs, counter, epoch);
}

void p2p_mc_ag_push(
    torch::Tensor x_local, torch::Tensor sf_local,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    p2p_mc_ag_push_off(x_local, sf_local, topk_ids, topk_weights, M, rank, rank * M, mc_buf, sf_off, topk_off, s0, s1, s2, s3, counter, epoch);
}

void p2p_mc_ag_quant_push_off(
    torch::Tensor x_bf16,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    SigPtrs<4> sigs{{(uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3}};
    launch_ag_quant_push<4>(x_bf16, topk_ids, topk_weights, M, topk_ids.size(1), rank, row_offset, mc_buf, sf_off, topk_off, sigs, counter, epoch);
}

void p2p_mc_ag_quant_push(
    torch::Tensor x_bf16,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    p2p_mc_ag_quant_push_off(x_bf16, topk_ids, topk_weights, M, rank, rank * M, mc_buf, sf_off, topk_off, s0, s1, s2, s3, counter, epoch);
}

void p2p_mc_rs_bf16_off(
    torch::Tensor out, c10::optional<torch::Tensor> shared,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    SigPtrs<4> sigs{{(uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3}};
    launch_rs_bf16<4>(out, shared, M, rank, row_offset, mc_buf, sigs, counter, epoch);
}

void p2p_mc_rs_bf16(
    torch::Tensor out, c10::optional<torch::Tensor> shared,
    int64_t M, int64_t rank, int64_t mc_buf,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    p2p_mc_rs_bf16_off(out, shared, M, rank, rank * M, mc_buf, s0, s1, s2, s3, counter, epoch);
}

// --- World=8 entrypoints (EP8 intra-node NVLS) ---
void p2p_mc_ag_push_off_w8(
    torch::Tensor x_local, torch::Tensor sf_local,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    int64_t s4, int64_t s5, int64_t s6, int64_t s7,
    torch::Tensor counter, torch::Tensor epoch)
{
    SigPtrs<8> sigs{{(uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
                     (uint64_t)s4, (uint64_t)s5, (uint64_t)s6, (uint64_t)s7}};
    launch_ag_push<8>(x_local, sf_local, topk_ids, topk_weights, M, topk_ids.size(1), rank, row_offset, mc_buf, sf_off, topk_off, sigs, counter, epoch);
}

void p2p_mc_ag_quant_push_off_w8(
    torch::Tensor x_bf16,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    int64_t s4, int64_t s5, int64_t s6, int64_t s7,
    torch::Tensor counter, torch::Tensor epoch)
{
    SigPtrs<8> sigs{{(uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
                     (uint64_t)s4, (uint64_t)s5, (uint64_t)s6, (uint64_t)s7}};
    launch_ag_quant_push<8>(x_bf16, topk_ids, topk_weights, M, topk_ids.size(1), rank, row_offset, mc_buf, sf_off, topk_off, sigs, counter, epoch);
}

void p2p_mc_rs_bf16_off_w8(
    torch::Tensor out, c10::optional<torch::Tensor> shared,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    int64_t s4, int64_t s5, int64_t s6, int64_t s7,
    torch::Tensor counter, torch::Tensor epoch)
{
    SigPtrs<8> sigs{{(uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
                     (uint64_t)s4, (uint64_t)s5, (uint64_t)s6, (uint64_t)s7}};
    launch_rs_bf16<8>(out, shared, M, rank, row_offset, mc_buf, sigs, counter, epoch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("p2p_mc_ag_push", &p2p_mc_ag_push, "NVLS multicast AG push (pre-quantized, W=4)");
    m.def("p2p_mc_ag_push_off", &p2p_mc_ag_push_off, "NVLS multicast AG push with explicit row_offset (W=4)");
    m.def("p2p_mc_ag_quant_push", &p2p_mc_ag_quant_push, "NVLS multicast AG fused MXFP8 quant + push (W=4)");
    m.def("p2p_mc_ag_quant_push_off", &p2p_mc_ag_quant_push_off, "NVLS multicast AG fused MXFP8 quant + push with explicit row_offset (W=4)");
    m.def("p2p_mc_rs_bf16", &p2p_mc_rs_bf16, "NVLS multicast RS BF16 + optional shared add (W=4)");
    m.def("p2p_mc_rs_bf16_off", &p2p_mc_rs_bf16_off, "NVLS multicast RS BF16 + optional shared add with explicit row_offset (W=4)");
    m.def("p2p_mc_ag_push_off_w8", &p2p_mc_ag_push_off_w8, "NVLS multicast AG push with explicit row_offset (W=8)");
    m.def("p2p_mc_ag_quant_push_off_w8", &p2p_mc_ag_quant_push_off_w8, "NVLS multicast AG fused MXFP8 quant + push with explicit row_offset (W=8)");
    m.def("p2p_mc_rs_bf16_off_w8", &p2p_mc_rs_bf16_off_w8, "NVLS multicast RS BF16 + optional shared add with explicit row_offset (W=8)");
}
