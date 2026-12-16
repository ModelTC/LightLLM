#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__device__ __forceinline__ void sys_store_release_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t sys_load_acquire_u32(uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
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

// Pre-quantized NVLS Multicast AG Push (zero quant overhead when mhc_post_combine_norm_sm103 provides x_fp8 + moe_sf!)
template <typename IdxT>
__global__ void p2p_mc_ag_push_kernel(
    const uint8_t* __restrict__ x_local,       // [M, 5120]
    const uint8_t* __restrict__ sf_local,      // [M, 160]
    const IdxT* __restrict__ topk_ids,         // [M, 6] int32 or int64
    const float* __restrict__ topk_weights,    // [M, 6] float32
    int M, int rank, int64_t row_offset,
    uint64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    uint64_t sig0, uint64_t sig1, uint64_t sig2, uint64_t sig3,
    uint32_t* local_counter, uint32_t* epoch_ptr)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    uint32_t epoch = *epoch_ptr;

    int total_x_vec = M * 320;
    int64_t x_dst_off = row_offset * 5120;
    const uint4* x_src = reinterpret_cast<const uint4*>(x_local);
    uint8_t* x_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + x_dst_off);
    for (int i = tid; i < total_x_vec; i += stride) {
        multimem_st_v4_f32(x_mc_dst + (int64_t)i * 16, x_src[i]);
    }

    int total_sf_vec = M * 10;
    int64_t sf_dst_off = sf_off + row_offset * 160;
    const uint4* sf_src = reinterpret_cast<const uint4*>(sf_local);
    uint8_t* sf_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + sf_dst_off);
    for (int i = tid; i < total_sf_vec; i += stride) {
        multimem_st_v4_f32(sf_mc_dst + (int64_t)i * 16, sf_src[i]);
    }

    int total_tk = M * 6;
    int64_t tk_dst_off = topk_off + row_offset * 24;
    uint32_t* tk_mc_dst = reinterpret_cast<uint32_t*>(mc_buf + tk_dst_off);
    for (int i = tid; i < total_tk; i += stride) {
        uint32_t id = static_cast<uint32_t>(topk_ids[i]);
        __nv_bfloat16 w_bf16 = __float2bfloat16_rn(topk_weights[i]);
        uint16_t w_bits = *reinterpret_cast<uint16_t*>(&w_bf16);
        uint32_t packed = (id << 16) | static_cast<uint32_t>(w_bits);
        multimem_st_b32(tk_mc_dst + i, packed);
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(local_counter, 1u) + 1u == gridDim.x) {
            *local_counter = 0u;
            *epoch_ptr = epoch + 1u;
            uint64_t sigs[4] = {sig0, sig1, sig2, sig3};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                sys_store_release_u32(reinterpret_cast<uint32_t*>(sigs[p]) + rank, epoch);
            }
            uint32_t* my_sig = reinterpret_cast<uint32_t*>(sigs[rank]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                while (sys_load_acquire_u32(my_sig + p) < epoch) {}
            }
        }
    }
}

// Fused BF16->MXFP8 quantize + NVLS Multicast AG Push (for layers without _sm103_moe_sf, e.g. Layer 0 / Engram)
// Each warp processes 8 groups of 32 elements (4 threads per group of 32 = 8 bf16 per thread!)
template <typename IdxT>
__global__ void p2p_mc_ag_quant_push_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,  // [M, 5120]
    const IdxT* __restrict__ topk_ids,         // [M, 6]
    const float* __restrict__ topk_weights,    // [M, 6]
    int M, int rank, int64_t row_offset,
    uint64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    uint64_t sig0, uint64_t sig1, uint64_t sig2, uint64_t sig3,
    uint32_t* local_counter, uint32_t* epoch_ptr)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    uint32_t epoch = *epoch_ptr;

    // 4 threads collaborate on 1 group of 32 elements (each thread loads 1 uint4 = 8 bf16)
    // Total groups = M * 160; total thread-items = M * 640
    int total_items = M * 640;
    int64_t x_dst_off = row_offset * 5120;
    int64_t sf_dst_off = sf_off + row_offset * 160;
    const uint4* x_src = reinterpret_cast<const uint4*>(x_bf16);
    uint8_t* x_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + x_dst_off);
    uint8_t* sf_mc_dst = reinterpret_cast<uint8_t*>(mc_buf + sf_dst_off);

    // Process in multiples of 16 threads (4 groups = 4 bytes of sf -> 1 multimem.st.b32!)
    // Since stride = gridDim.x * 256 is a multiple of 16, all 16 threads in each half-warp stay in lockstep!
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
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
            // Reduce amax across 4 threads in the group (XOR 1, XOR 2)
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
            // Each pair of consecutive threads writes 16 bytes -> just do 2x b32 or combine via shfl!
            uint32_t p_w0 = __shfl_down_sync(0xffffffff, w0, 1);
            uint32_t p_w1 = __shfl_down_sync(0xffffffff, w1, 1);
            if ((lane & 1) == 0) {
                uint4 out16 = make_uint4(w0, w1, p_w0, p_w1);
                multimem_st_v4_f32(x_mc_dst + (int64_t)i * 8, out16);
            }
            // Pack 4 consecutive groups' exponents (lanes 0, 4, 8, 12 in each 16-lane chunk) into 1 uint32!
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

    int total_tk = M * 6;
    int64_t tk_dst_off = topk_off + row_offset * 24;
    uint32_t* tk_mc_dst = reinterpret_cast<uint32_t*>(mc_buf + tk_dst_off);
    for (int i = tid; i < total_tk; i += stride) {
        uint32_t id = static_cast<uint32_t>(topk_ids[i]);
        __nv_bfloat16 w_bf16 = __float2bfloat16_rn(topk_weights[i]);
        uint16_t w_bits = *reinterpret_cast<uint16_t*>(&w_bf16);
        uint32_t packed = (id << 16) | static_cast<uint32_t>(w_bits);
        multimem_st_b32(tk_mc_dst + i, packed);
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(local_counter, 1u) + 1u == gridDim.x) {
            *local_counter = 0u;
            *epoch_ptr = epoch + 1u;
            uint64_t sigs[4] = {sig0, sig1, sig2, sig3};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                sys_store_release_u32(reinterpret_cast<uint32_t*>(sigs[p]) + rank, epoch);
            }
            uint32_t* my_sig = reinterpret_cast<uint32_t*>(sigs[rank]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                while (sys_load_acquire_u32(my_sig + p) < epoch) {}
            }
        }
    }
}

__global__ void p2p_mc_rs_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ shared,
    int M, int rank, int64_t row_offset,
    uint64_t mc_buf,
    uint64_t sig0, uint64_t sig1, uint64_t sig2, uint64_t sig3,
    uint32_t* local_counter, uint32_t* epoch_ptr)
{
    uint32_t epoch = *epoch_ptr;
    uint64_t sigs[4] = {sig0, sig1, sig2, sig3};
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            sys_store_release_u32(reinterpret_cast<uint32_t*>(sigs[p]) + 4 + rank, epoch);
        }
    }
    if (threadIdx.x == 0) {
        uint32_t* my_sig = reinterpret_cast<uint32_t*>(sigs[rank]) + 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            while (sys_load_acquire_u32(my_sig + p) < epoch) {}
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
    if (sh_src == nullptr) {
        for (int i = tid; i < total_vec; i += stride) {
            dst[i] = multimem_ld_reduce_add_bf16x8(mc_src + (int64_t)i * 16);
        }
    } else {
        for (int i = tid; i < total_vec; i += stride) {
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

void p2p_mc_ag_push_off(
    torch::Tensor x_local, torch::Tensor sf_local,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    int64_t M, int64_t rank, int64_t row_offset, int64_t mc_buf,
    int64_t sf_off, int64_t topk_off,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    int blocks = std::min((int)((M * 320 + 255) / 256), 148);
    if (blocks < 1) blocks = 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (topk_ids.scalar_type() == torch::kInt64) {
        p2p_mc_ag_push_kernel<int64_t><<<blocks, 256, 0, stream>>>(
            (const uint8_t*)x_local.data_ptr(), (const uint8_t*)sf_local.data_ptr(),
            (const int64_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            (uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
            (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    } else {
        p2p_mc_ag_push_kernel<int32_t><<<blocks, 256, 0, stream>>>(
            (const uint8_t*)x_local.data_ptr(), (const uint8_t*)sf_local.data_ptr(),
            (const int32_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            (uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
            (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    }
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
    int blocks = std::min((int)((M * 640 + 255) / 256), 148);
    if (blocks < 1) blocks = 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (topk_ids.scalar_type() == torch::kInt64) {
        p2p_mc_ag_quant_push_kernel<int64_t><<<blocks, 256, 0, stream>>>(
            (const __nv_bfloat16*)x_bf16.data_ptr(),
            (const int64_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            (uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
            (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    } else {
        p2p_mc_ag_quant_push_kernel<int32_t><<<blocks, 256, 0, stream>>>(
            (const __nv_bfloat16*)x_bf16.data_ptr(),
            (const int32_t*)topk_ids.data_ptr(), (const float*)topk_weights.data_ptr(),
            (int)M, (int)rank, row_offset, (uint64_t)mc_buf, sf_off, topk_off,
            (uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
            (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
    }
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
    int blocks = std::min((int)((M * 640 + 255) / 256), 148);
    if (blocks < 1) blocks = 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* sh_ptr = (shared.has_value() && shared.value().defined())
        ? (const __nv_bfloat16*)shared.value().data_ptr()
        : nullptr;
    p2p_mc_rs_bf16_kernel<<<blocks, 256, 0, stream>>>(
        (__nv_bfloat16*)out.data_ptr(), sh_ptr,
        (int)M, (int)rank, row_offset, (uint64_t)mc_buf,
        (uint64_t)s0, (uint64_t)s1, (uint64_t)s2, (uint64_t)s3,
        (uint32_t*)counter.data_ptr(), (uint32_t*)epoch.data_ptr());
}

void p2p_mc_rs_bf16(
    torch::Tensor out, c10::optional<torch::Tensor> shared,
    int64_t M, int64_t rank, int64_t mc_buf,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3,
    torch::Tensor counter, torch::Tensor epoch)
{
    p2p_mc_rs_bf16_off(out, shared, M, rank, rank * M, mc_buf, s0, s1, s2, s3, counter, epoch);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("p2p_mc_ag_push", &p2p_mc_ag_push, "NVLS multicast AG push (pre-quantized)");
    m.def("p2p_mc_ag_push_off", &p2p_mc_ag_push_off, "NVLS multicast AG push with explicit row_offset");
    m.def("p2p_mc_ag_quant_push", &p2p_mc_ag_quant_push, "NVLS multicast AG fused MXFP8 quant + push");
    m.def("p2p_mc_ag_quant_push_off", &p2p_mc_ag_quant_push_off, "NVLS multicast AG fused MXFP8 quant + push with explicit row_offset");
    m.def("p2p_mc_rs_bf16", &p2p_mc_rs_bf16, "NVLS multicast RS BF16 + optional shared add");
    m.def("p2p_mc_rs_bf16_off", &p2p_mc_rs_bf16_off, "NVLS multicast RS BF16 + optional shared add with explicit row_offset");
}
