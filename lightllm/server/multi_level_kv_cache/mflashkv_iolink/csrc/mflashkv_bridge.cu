// C++/CUDA bridge for MiniMax-AI/MFlashKV IoLink (mflashkv::cuda) with an in-process
// CUDA-stream + CUDA-Graph-captureable GPU loopback emulator when DOCA 3.4 / libmflashkv_cuda
// is not present at build time.
//
// Build (loopback + CUDA kernels, no DOCA required):
//   nvcc -std=c++17 -O2 -shared -Xcompiler=-fPIC -gencode arch=compute_90,code=sm_90
//        mflashkv_bridge.cu -o libmflashkv_bridge.so -lcudart
//
// Build (with real MiniMax-AI/MFlashKV + DOCA 3.4 GPUNetIO):
//   nvcc -std=c++17 -O2 -shared -DMFLASHKV_WITH_DOCA=1 -DDOCA_ALLOW_EXPERIMENTAL_API
//        -I<MFLASHKV_ROOT>/include -I/opt/mellanox/doca/include -Xcompiler=-fPIC
//        mflashkv_bridge.cu <MFLASHKV_BUILD>/libmflashkv_cuda.a
//        -L/opt/mellanox/doca/lib/x86_64-linux-gnu -ldoca_verbs -ldoca_common
//        -libverbs -lmlx5 -lcuda -lcudart -o libmflashkv_bridge.so

#include <cuda_runtime.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

#ifdef MFLASHKV_WITH_DOCA
#include "mflashkv/cuda.hpp"
#endif

extern "C" {

struct BridgeLinkStats {
    uint64_t nvme_submitted;
    uint64_t cq_reads;
    uint64_t data_reads;
    uint64_t sq_doorbells;
    uint64_t cq_doorbells;
    uint64_t rdma_ops;
    uint64_t batches;
    uint64_t failures;
    uint32_t fault;
    uint32_t reserved;
};

// Host-supplied contiguous extent descriptor expanded on GPU into per-4KiB IoRequests.
struct BridgeExtentOp {
    uint32_t link_idx;
    uint32_t block_count;
    uint64_t start_lba;
    uint64_t gpu_addr;
    uint32_t lkey;
    uint32_t dst_offset; // Offset within link's d_items array
};

} // extern "C"

namespace {

constexpr int kBridgeAbiVersion = 6; // Matches MFLASHKV_ABI in target_uapi.h
constexpr uint32_t kBlockBytes = 4096;
constexpr uint32_t kLoopbackCtasPerLink = 16;

// Mirror of mflashkv shared ABI descriptors from include/mflashkv/batch.hpp.
// When MFLASHKV_WITH_DOCA is enabled, static_asserts below enforce binary identity.
enum class BridgeOp : uint32_t { Read = 0, Write = 1 };
enum class BridgeReadPolicy : uint32_t { Fused = 0, Pipelined = 1 };
enum class BridgeIoCode : uint32_t {
    Pending = 0,
    Success = 1,
    NvmeError = 2,
    TransportError = 3,
    NotCompleted = 4,
};
enum class BridgeLinkLifecycle : uint32_t {
    Empty = 0,
    Prepared = 1,
    Ready = 2,
    Closing = 3,
    RecoveryRequired = 4,
};

struct alignas(64) BridgeIoStatus {
    BridgeIoCode code = BridgeIoCode::NotCompleted;
    uint8_t nvme_sct = 0;
    uint8_t nvme_sc = 0;
    uint16_t reserved = 0;
};

struct BridgeIoRequest {
    uint64_t block_id = 0;
    uint8_t* address = nullptr;
    uint32_t lkey = 0;
};

struct BridgeRequestView {
    const BridgeIoRequest* items = nullptr;
    const uint32_t* count = nullptr;
    uint32_t capacity = 0;
};

struct BridgeIoBatch {
    void* link = nullptr;
    BridgeRequestView requests{};
    BridgeIoStatus* results = nullptr;
};

static_assert(sizeof(BridgeIoRequest) == 24, "IoRequest ABI mismatch");
static_assert(sizeof(BridgeIoStatus) == 64 && alignof(BridgeIoStatus) == 64, "IoStatus ABI mismatch");
static_assert(std::is_trivially_copyable_v<BridgeIoBatch>, "IoBatch must be trivially copyable");

#ifdef MFLASHKV_WITH_DOCA
static_assert(sizeof(BridgeIoRequest) == sizeof(mflashkv::IoRequest), "DOCA IoRequest size mismatch");
static_assert(sizeof(BridgeIoStatus) == sizeof(mflashkv::IoStatus), "DOCA IoStatus size mismatch");
static_assert(sizeof(BridgeIoBatch) == sizeof(mflashkv::IoBatch), "DOCA IoBatch size mismatch");
#endif

struct LoopbackDeviceLink {
    uint64_t link_id;
    uint8_t* storage;     // Device memory backing NVMe namespace [block_count * 4096]
    uint64_t first_block;
    uint64_t block_count;
    uint32_t queue_depth;
    uint32_t fault;
    uint32_t pending_op;
    uint32_t pending_count;
    uint32_t finished_ctas;
    uint32_t wave_failures;
    BridgeLinkStats stats;
};

struct BridgeContext {
    int gpu = 0;
    bool use_loopback = true;
    uint64_t next_link_id = 1;
    uint32_t next_lkey = 0x1000;
    std::mutex mu;
#ifdef MFLASHKV_WITH_DOCA
    mflashkv::cuda::IoContext* doca_ctx = nullptr;
#endif
};

struct BridgeBuffer {
    BridgeContext* ctx = nullptr;
    void* gpu_ptr = nullptr;
    size_t bytes = 0;
    uint32_t lkey = 0;
#ifdef MFLASHKV_WITH_DOCA
    mflashkv::cuda::IoBuffer doca_buf{};
#endif
};

struct BridgeLink {
    BridgeContext* ctx = nullptr;
    uint32_t ssd_id = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
    uint32_t queue_depth = 256;
    BridgeLinkLifecycle lifecycle = BridgeLinkLifecycle::Empty;
    // Loopback resources
    uint8_t* d_storage = nullptr;
    LoopbackDeviceLink* d_loopback_link = nullptr;
#ifdef MFLASHKV_WITH_DOCA
    mflashkv::cuda::IoLink doca_link{};
#endif
};

// Pre-allocated, CUDA-Graph-friendly multi-link batch execution plan.
struct BridgeBatchPlan {
    BridgeContext* ctx = nullptr;
    uint32_t num_links = 0;
    uint32_t max_requests_per_link = 0;
    uint32_t max_extents = 0;
    std::vector<BridgeLink*> links;

    BridgeIoBatch* d_batches = nullptr;
    BridgeIoRequest* d_items = nullptr;
    uint32_t* d_counts = nullptr;
    BridgeIoStatus* d_results = nullptr;
    BridgeExtentOp* d_extents = nullptr;
    uint32_t* d_error_summary = nullptr; // [0]=error_count, [1]=first_error_code

    // Pinned host staging buffers for zero-sync H2D/D2H transfers
    BridgeExtentOp* h_extents_pinned = nullptr;
    uint32_t* h_counts_pinned = nullptr;
    uint32_t* h_error_summary_pinned = nullptr;

    // Cached CUDA graphs for Read and Write replay (split submit + finish + verify)
    cudaGraph_t read_graph = nullptr;
    cudaGraphExec_t read_graph_exec = nullptr;
    uint32_t read_graph_policy = 0;
    cudaGraph_t write_graph = nullptr;
    cudaGraphExec_t write_graph_exec = nullptr;
};

int cuda_err_to_errno(cudaError_t err) {
    if (err == cudaSuccess) return 0;
    if (err == cudaErrorMemoryAllocation) return -ENOMEM;
    if (err == cudaErrorInvalidValue || err == cudaErrorInvalidDevice) return -EINVAL;
    if (err == cudaErrorStreamCaptureInvalidated || err == cudaErrorStreamCaptureUnsupported) return -ECANCELED;
    return -EIO;
}

// ============================================================================
// GPU Loopback Kernels & Fast Extent-to-IoRequest Expander
// ============================================================================

__global__ void expand_extents_kernel(
    const BridgeExtentOp* __restrict__ extents,
    uint32_t num_extents,
    BridgeIoRequest* __restrict__ all_items,
    uint32_t max_requests_per_link) {
    const uint32_t ext_idx = blockIdx.x;
    if (ext_idx >= num_extents) return;
    const BridgeExtentOp ext = extents[ext_idx];
    BridgeIoRequest* dst = all_items + size_t(ext.link_idx) * max_requests_per_link + ext.dst_offset;
    for (uint32_t i = threadIdx.x; i < ext.block_count; i += blockDim.x) {
        dst[i].block_id = ext.start_lba + i;
        dst[i].address = reinterpret_cast<uint8_t*>(ext.gpu_addr + uint64_t(i) * kBlockBytes);
        dst[i].lkey = ext.lkey;
    }
}

__global__ void loopback_submit_kernel(const BridgeIoBatch* __restrict__ batches, BridgeOp op) {
    const BridgeIoBatch b = batches[blockIdx.x];
    auto* link = static_cast<LoopbackDeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t cap = b.requests.capacity;
    const uint32_t limit = count < cap ? count : cap;

    const bool valid = (count > 0 && count <= cap && link->fault == 0);
    if (threadIdx.x == 0) {
        link->pending_op = static_cast<uint32_t>(op);
        link->pending_count = valid ? count : 0;
        link->finished_ctas = 0;
        link->wave_failures = 0;
    }

    const BridgeIoCode init_code =
        valid ? BridgeIoCode::Pending
              : (link->fault ? BridgeIoCode::TransportError : BridgeIoCode::NotCompleted);
    for (uint32_t i = threadIdx.x; i < limit; i += blockDim.x) {
        b.results[i].code = init_code;
        b.results[i].nvme_sct = 0;
        b.results[i].nvme_sc = 0;
        b.results[i].reserved = 0;
    }
}

// 256 threads/CTA * 16 bytes (uint4) = 4,096 bytes = 1 exact NVMe block per vectorized copy step.
__global__ void loopback_finish_kernel(const BridgeIoBatch* __restrict__ batches, BridgeReadPolicy policy) {
    (void)policy;
    const BridgeIoBatch b = batches[blockIdx.x];
    auto* link = static_cast<LoopbackDeviceLink*>(b.link);
    const uint32_t count = link->pending_count;
    if (count == 0) return;

    const BridgeOp op = static_cast<BridgeOp>(link->pending_op);
    uint32_t local_failures = 0;

    for (uint32_t req_idx = blockIdx.y; req_idx < count; req_idx += gridDim.y) {
        const BridgeIoRequest req = b.requests.items[req_idx];
        const bool lba_ok = (req.block_id < link->block_count);
        const bool ptr_ok =
            (req.address != nullptr) && ((reinterpret_cast<uintptr_t>(req.address) & (kBlockBytes - 1ULL)) == 0);

        if (!lba_ok) {
            if (threadIdx.x == 0) {
                b.results[req_idx].code = BridgeIoCode::NvmeError;
                b.results[req_idx].nvme_sct = 0;
                b.results[req_idx].nvme_sc = 0x80; // NVMe LBA Out of Range
                b.results[req_idx].reserved = 0;
                local_failures += 1;
            }
            continue;
        }
        if (!ptr_ok) {
            if (threadIdx.x == 0) {
                b.results[req_idx].code = BridgeIoCode::TransportError;
                b.results[req_idx].nvme_sct = 0;
                b.results[req_idx].nvme_sc = 0;
                b.results[req_idx].reserved = 0;
                local_failures += 1;
            }
            continue;
        }

        uint8_t* storage_blk = link->storage + req.block_id * uint64_t(kBlockBytes);
        uint4* dst4 = reinterpret_cast<uint4*>(op == BridgeOp::Read ? req.address : storage_blk);
        const uint4* src4 = reinterpret_cast<const uint4*>(op == BridgeOp::Read ? storage_blk : req.address);
        // 256 threads * 16 bytes = 4096 bytes
        dst4[threadIdx.x] = src4[threadIdx.x];
        __syncthreads();

        if (threadIdx.x == 0) {
            b.results[req_idx].code = BridgeIoCode::Success;
            b.results[req_idx].nvme_sct = 0;
            b.results[req_idx].nvme_sc = 0;
            b.results[req_idx].reserved = 0;
        }
    }

    if (threadIdx.x == 0) {
        if (local_failures > 0) {
            atomicAdd(&link->wave_failures, local_failures);
        }
        __threadfence();
        const uint32_t done = atomicAdd(&link->finished_ctas, 1U) + 1U;
        if (done == gridDim.y) {
            const uint32_t fails = link->wave_failures;
            const uint32_t waves = (count + link->queue_depth - 2U) / (link->queue_depth - 1U);
            link->stats.nvme_submitted += count;
            link->stats.cq_reads += waves;
            if (op == BridgeOp::Read) {
                link->stats.data_reads += (count - fails);
            }
            link->stats.sq_doorbells += waves;
            link->stats.cq_doorbells += waves;
            link->stats.rdma_ops += count + 2ULL * waves;
            link->stats.batches += 1;
            link->stats.failures += fails;
            link->pending_count = 0;
            link->finished_ctas = 0;
            link->wave_failures = 0;
        }
    }
}

__global__ void check_results_kernel(
    const BridgeIoBatch* __restrict__ batches,
    uint32_t num_batches,
    uint32_t* __restrict__ error_summary) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        error_summary[0] = 0;
        error_summary[1] = static_cast<uint32_t>(BridgeIoCode::Success);
    }
    __syncthreads();

    uint32_t local_errs = 0;
    uint32_t local_code = static_cast<uint32_t>(BridgeIoCode::Success);
    for (uint32_t b_idx = blockIdx.x; b_idx < num_batches; b_idx += gridDim.x) {
        const BridgeIoBatch b = batches[b_idx];
        const uint32_t count = *b.requests.count;
        const uint32_t cap = b.requests.capacity;
        if (count > cap) {
            if (threadIdx.x == 0) {
                local_errs += 1;
                local_code = static_cast<uint32_t>(BridgeIoCode::NotCompleted);
            }
            continue;
        }
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
            const BridgeIoCode c = b.results[i].code;
            if (c != BridgeIoCode::Success) {
                local_errs += 1;
                local_code = static_cast<uint32_t>(c);
            }
        }
    }
    if (local_errs > 0) {
        atomicAdd(&error_summary[0], local_errs);
        atomicCAS(&error_summary[1], static_cast<uint32_t>(BridgeIoCode::Success), local_code);
    }
}

int enqueue_submit_internal(
    BridgeContext* ctx,
    const BridgeIoBatch* d_batches,
    uint32_t num_batches,
    cudaStream_t stream,
    BridgeOp op) {
    if (num_batches == 0) return 0;
    if (!ctx || !d_batches) return -EINVAL;
    if (op != BridgeOp::Read && op != BridgeOp::Write) return -EINVAL;

#ifdef MFLASHKV_WITH_DOCA
    if (!ctx->use_loopback) {
        auto doca_op = (op == BridgeOp::Read) ? mflashkv::Operation::Read : mflashkv::Operation::Write;
        return mflashkv::cuda::submit_batches(
            reinterpret_cast<const mflashkv::IoBatch*>(d_batches), num_batches, stream, doca_op);
    }
#endif
    loopback_submit_kernel<<<num_batches, 256, 0, stream>>>(d_batches, op);
    return cuda_err_to_errno(cudaGetLastError());
}

int enqueue_finish_internal(
    BridgeContext* ctx,
    const BridgeIoBatch* d_batches,
    uint32_t num_batches,
    cudaStream_t stream,
    BridgeReadPolicy policy) {
    if (num_batches == 0) return 0;
    if (!ctx || !d_batches) return -EINVAL;
    if (policy != BridgeReadPolicy::Fused && policy != BridgeReadPolicy::Pipelined) return -EINVAL;

#ifdef MFLASHKV_WITH_DOCA
    if (!ctx->use_loopback) {
        auto doca_pol = (policy == BridgeReadPolicy::Fused)
                            ? mflashkv::cuda::ReadPolicy::Fused
                            : mflashkv::cuda::ReadPolicy::Pipelined;
        return mflashkv::cuda::finish_batches(
            reinterpret_cast<const mflashkv::IoBatch*>(d_batches), num_batches, stream, doca_pol);
    }
#endif
    dim3 grid(num_batches, kLoopbackCtasPerLink);
    loopback_finish_kernel<<<grid, 256, 0, stream>>>(d_batches, policy);
    return cuda_err_to_errno(cudaGetLastError());
}

int capture_plan_graph(
    BridgeBatchPlan* plan,
    BridgeOp op,
    BridgeReadPolicy policy,
    cudaStream_t stream,
    cudaGraph_t* out_graph,
    cudaGraphExec_t* out_exec) {
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) return cuda_err_to_errno(err);

    int rc = enqueue_submit_internal(plan->ctx, plan->d_batches, plan->num_links, stream, op);
    if (rc == 0) {
        rc = enqueue_finish_internal(plan->ctx, plan->d_batches, plan->num_links, stream, policy);
    }
    if (rc == 0) {
        check_results_kernel<<<1, 256, 0, stream>>>(plan->d_batches, plan->num_links, plan->d_error_summary);
        rc = cuda_err_to_errno(cudaGetLastError());
    }
    if (rc == 0) {
        err = cudaMemcpyAsync(
            plan->h_error_summary_pinned,
            plan->d_error_summary,
            2 * sizeof(uint32_t),
            cudaMemcpyDeviceToHost,
            stream);
        rc = cuda_err_to_errno(err);
    }

    cudaGraph_t graph = nullptr;
    cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
    if (rc != 0 || end_err != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        return rc != 0 ? rc : cuda_err_to_errno(end_err);
    }

    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(graph);
        return cuda_err_to_errno(err);
    }

    *out_graph = graph;
    *out_exec = exec;
    return 0;
}

} // namespace

extern "C" {

int mflashkv_bridge_has_doca(void) {
#ifdef MFLASHKV_WITH_DOCA
    return 1;
#else
    return 0;
#endif
}

int mflashkv_bridge_abi_version(void) {
    return kBridgeAbiVersion;
}

int mflashkv_bridge_create_context(
    int gpu,
    const char* hca,
    int gid_index,
    uint64_t timeout_ns,
    uint32_t rd_atomic,
    uint32_t port,
    uint32_t path_mtu,
    uint32_t traffic_class,
    int use_loopback,
    void** out_ctx) {
    if (!out_ctx) return -EINVAL;
    *out_ctx = nullptr;

    cudaError_t cerr = cudaSetDevice(gpu);
    if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);

    auto ctx = std::make_unique<BridgeContext>();
    ctx->gpu = gpu;
    ctx->use_loopback = (use_loopback != 0);

#ifdef MFLASHKV_WITH_DOCA
    if (!ctx->use_loopback) {
        mflashkv::cuda::ContextOptions opts{};
        opts.gpu = gpu;
        opts.hca = hca;
        opts.gid_index = gid_index;
        opts.timeout_ns = timeout_ns ? timeout_ns : 5000000000ULL;
        opts.rd_atomic = rd_atomic ? rd_atomic : 16;
        opts.port = port ? port : 1;
        opts.path_mtu = path_mtu;
        opts.traffic_class = traffic_class;
        int rc = mflashkv::cuda::create_context(opts, &ctx->doca_ctx);
        if (rc != 0) return rc;
    }
#else
    (void)hca;
    (void)gid_index;
    (void)timeout_ns;
    (void)rd_atomic;
    (void)port;
    (void)path_mtu;
    (void)traffic_class;
    if (!ctx->use_loopback) {
        return -ENOTSUP;
    }
#endif

    *out_ctx = ctx.release();
    return 0;
}

int mflashkv_bridge_close_context(void** ctx_ptr) {
    if (!ctx_ptr || !*ctx_ptr) return 0;
    auto* ctx = static_cast<BridgeContext*>(*ctx_ptr);
    int rc = 0;
#ifdef MFLASHKV_WITH_DOCA
    if (!ctx->use_loopback && ctx->doca_ctx) {
        rc = mflashkv::cuda::close_context(&ctx->doca_ctx);
        if (rc != 0) return rc;
    }
#endif
    delete ctx;
    *ctx_ptr = nullptr;
    return rc;
}

int mflashkv_bridge_register_buffer(
    void* ctx_raw,
    void* gpu_ptr,
    size_t bytes,
    void** out_buf,
    uint32_t* out_lkey) {
    if (!ctx_raw || !gpu_ptr || bytes == 0 || !out_buf || !out_lkey) return -EINVAL;
    auto* ctx = static_cast<BridgeContext*>(ctx_raw);
    auto buf = std::make_unique<BridgeBuffer>();
    buf->ctx = ctx;
    buf->gpu_ptr = gpu_ptr;
    buf->bytes = bytes;

#ifdef MFLASHKV_WITH_DOCA
    if (!ctx->use_loopback) {
        int rc = mflashkv::cuda::register_buffer(ctx->doca_ctx, gpu_ptr, bytes, &buf->doca_buf);
        if (rc != 0) return rc;
        buf->lkey = buf->doca_buf.view.lkey;
    } else
#endif
    {
        std::lock_guard<std::mutex> g(ctx->mu);
        buf->lkey = ctx->next_lkey++;
    }

    *out_lkey = buf->lkey;
    *out_buf = buf.release();
    return 0;
}

int mflashkv_bridge_unregister_buffer(void* buf_raw) {
    if (!buf_raw) return 0;
    auto* buf = static_cast<BridgeBuffer*>(buf_raw);
#ifdef MFLASHKV_WITH_DOCA
    if (buf->ctx && !buf->ctx->use_loopback) {
        int rc = mflashkv::cuda::unregister_buffer(&buf->doca_buf);
        if (rc != 0) return rc;
    }
#endif
    delete buf;
    return 0;
}

int mflashkv_bridge_prepare_link(
    void* ctx_raw,
    uint32_t ssd_id,
    const void* endpoint_bytes,
    size_t endpoint_size,
    uint64_t first_block,
    uint64_t block_count,
    uint32_t queue_depth,
    void** out_link,
    void* local_peer_out,
    size_t local_peer_size) {
    if (!ctx_raw || !out_link) return -EINVAL;
    if (queue_depth != 256 && queue_depth != 512 && queue_depth != 1024 && queue_depth != 2048) {
        return -EINVAL;
    }
    auto* ctx = static_cast<BridgeContext*>(ctx_raw);
    cudaError_t cerr = cudaSetDevice(ctx->gpu);
    if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);

    auto link = std::make_unique<BridgeLink>();
    link->ctx = ctx;
    link->ssd_id = ssd_id;
    link->first_block = first_block;
    link->block_count = block_count;
    link->queue_depth = queue_depth;

#ifdef MFLASHKV_WITH_DOCA
    if (!ctx->use_loopback) {
        if (!endpoint_bytes || endpoint_size != sizeof(mflashkv_endpoint)) return -EINVAL;
        mflashkv::cuda::LinkOptions opts{};
        opts.ssd_id = ssd_id;
        std::memcpy(&opts.endpoint, endpoint_bytes, sizeof(mflashkv_endpoint));
        opts.first_block = first_block;
        opts.block_count = block_count;
        mflashkv_endpoint peer{};
        int rc = mflashkv::cuda::prepare_link(ctx->doca_ctx, opts, &link->doca_link, &peer);
        if (rc != 0) return rc;
        if (local_peer_out && local_peer_size >= sizeof(mflashkv_endpoint)) {
            std::memcpy(local_peer_out, &peer, sizeof(mflashkv_endpoint));
        }
        link->lifecycle = BridgeLinkLifecycle::Prepared;
        *out_link = link.release();
        return 0;
    }
#else
    (void)endpoint_bytes;
    (void)endpoint_size;
#endif

    if (block_count == 0) return -EINVAL;
    const size_t storage_bytes = size_t(block_count) * kBlockBytes;
    cerr = cudaMalloc(&link->d_storage, storage_bytes);
    if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);
    cerr = cudaMemset(link->d_storage, 0, storage_bytes);
    if (cerr != cudaSuccess) {
        cudaFree(link->d_storage);
        return cuda_err_to_errno(cerr);
    }

    cerr = cudaMalloc(&link->d_loopback_link, sizeof(LoopbackDeviceLink));
    if (cerr != cudaSuccess) {
        cudaFree(link->d_storage);
        return cuda_err_to_errno(cerr);
    }

    LoopbackDeviceLink host_desc{};
    {
        std::lock_guard<std::mutex> g(ctx->mu);
        host_desc.link_id = ctx->next_link_id++;
    }
    host_desc.storage = link->d_storage;
    host_desc.first_block = first_block;
    host_desc.block_count = block_count;
    host_desc.queue_depth = queue_depth;
    host_desc.fault = 0;

    cerr = cudaMemcpy(link->d_loopback_link, &host_desc, sizeof(LoopbackDeviceLink), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        cudaFree(link->d_loopback_link);
        cudaFree(link->d_storage);
        return cuda_err_to_errno(cerr);
    }

    if (local_peer_out && local_peer_size > 0) {
        std::memset(local_peer_out, 0, local_peer_size);
    }
    link->lifecycle = BridgeLinkLifecycle::Prepared;
    *out_link = link.release();
    return 0;
}

int mflashkv_bridge_activate_link(void* link_raw) {
    if (!link_raw) return -EINVAL;
    auto* link = static_cast<BridgeLink*>(link_raw);
    if (link->lifecycle != BridgeLinkLifecycle::Prepared) return -EINVAL;
#ifdef MFLASHKV_WITH_DOCA
    if (!link->ctx->use_loopback) {
        int rc = mflashkv::cuda::activate_link(&link->doca_link);
        if (rc != 0) return rc;
    }
#endif
    link->lifecycle = BridgeLinkLifecycle::Ready;
    return 0;
}

int mflashkv_bridge_query_link_state(const void* link_raw, uint32_t* out_state) {
    if (!link_raw || !out_state) return -EINVAL;
    const auto* link = static_cast<const BridgeLink*>(link_raw);
#ifdef MFLASHKV_WITH_DOCA
    if (!link->ctx->use_loopback) {
        mflashkv::cuda::LinkLifecycle st{};
        int rc = mflashkv::cuda::query_link_state(&link->doca_link, &st);
        if (rc != 0) return rc;
        *out_state = static_cast<uint32_t>(st);
        return 0;
    }
#endif
    *out_state = static_cast<uint32_t>(link->lifecycle);
    return 0;
}

int mflashkv_bridge_close_link(void* link_raw) {
    if (!link_raw) return 0;
    auto* link = static_cast<BridgeLink*>(link_raw);
#ifdef MFLASHKV_WITH_DOCA
    if (link->ctx && !link->ctx->use_loopback) {
        int rc = mflashkv::cuda::close_link(&link->doca_link);
        if (rc != 0) return rc;
    }
#endif
    if (link->d_loopback_link) {
        cudaFree(link->d_loopback_link);
        link->d_loopback_link = nullptr;
    }
    if (link->d_storage) {
        cudaFree(link->d_storage);
        link->d_storage = nullptr;
    }
    link->lifecycle = BridgeLinkLifecycle::Empty;
    delete link;
    return 0;
}

void* mflashkv_bridge_get_device_link(const void* link_raw) {
    if (!link_raw) return nullptr;
    const auto* link = static_cast<const BridgeLink*>(link_raw);
#ifdef MFLASHKV_WITH_DOCA
    if (!link->ctx->use_loopback) {
        return link->doca_link.device;
    }
#endif
    return link->d_loopback_link;
}

int mflashkv_bridge_get_link_stats(const void* link_raw, BridgeLinkStats* out_stats) {
    if (!link_raw || !out_stats) return -EINVAL;
    const auto* link = static_cast<const BridgeLink*>(link_raw);
    std::memset(out_stats, 0, sizeof(*out_stats));
#ifdef MFLASHKV_WITH_DOCA
    if (!link->ctx->use_loopback) {
        mflashkv::cuda::DeviceLink dev{};
        cudaError_t cerr = cudaMemcpy(&dev, link->doca_link.device, sizeof(dev), cudaMemcpyDeviceToHost);
        if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);
        out_stats->nvme_submitted = dev.statistics.nvme_submitted;
        out_stats->cq_reads = dev.statistics.cq_reads;
        out_stats->data_reads = dev.statistics.data_reads;
        out_stats->sq_doorbells = dev.statistics.sq_doorbells;
        out_stats->cq_doorbells = dev.statistics.cq_doorbells;
        out_stats->rdma_ops = dev.statistics.rdma_ops;
        out_stats->batches = dev.statistics.batches;
        out_stats->failures = dev.statistics.failures;
        out_stats->fault = dev.state.fault;
        return 0;
    }
#endif
    LoopbackDeviceLink host_desc{};
    cudaError_t cerr = cudaMemcpy(&host_desc, link->d_loopback_link, sizeof(host_desc), cudaMemcpyDeviceToHost);
    if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);
    *out_stats = host_desc.stats;
    out_stats->fault = host_desc.fault;
    return 0;
}

int mflashkv_bridge_submit_batches(
    void* ctx_raw,
    const void* d_batches,
    uint32_t num_batches,
    void* cuda_stream,
    uint32_t op) {
    return enqueue_submit_internal(
        static_cast<BridgeContext*>(ctx_raw),
        static_cast<const BridgeIoBatch*>(d_batches),
        num_batches,
        reinterpret_cast<cudaStream_t>(cuda_stream),
        static_cast<BridgeOp>(op));
}

int mflashkv_bridge_finish_batches(
    void* ctx_raw,
    const void* d_batches,
    uint32_t num_batches,
    void* cuda_stream,
    uint32_t read_policy) {
    return enqueue_finish_internal(
        static_cast<BridgeContext*>(ctx_raw),
        static_cast<const BridgeIoBatch*>(d_batches),
        num_batches,
        reinterpret_cast<cudaStream_t>(cuda_stream),
        static_cast<BridgeReadPolicy>(read_policy));
}

// ============================================================================
// Reusable Multi-Link Batch Plan (with CUDA Graph capture/replay)
// ============================================================================

int mflashkv_bridge_create_plan(
    void* ctx_raw,
    void** links_raw,
    uint32_t num_links,
    uint32_t max_requests_per_link,
    uint32_t max_extents,
    void** out_plan) {
    if (!ctx_raw || !links_raw || num_links == 0 || max_requests_per_link == 0 || max_extents == 0 || !out_plan) {
        return -EINVAL;
    }
    auto* ctx = static_cast<BridgeContext*>(ctx_raw);
    cudaError_t cerr = cudaSetDevice(ctx->gpu);
    if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);

    auto plan = std::make_unique<BridgeBatchPlan>();
    plan->ctx = ctx;
    plan->num_links = num_links;
    plan->max_requests_per_link = max_requests_per_link;
    plan->max_extents = max_extents;
    plan->links.resize(num_links);

    const size_t total_reqs = size_t(num_links) * max_requests_per_link;
    auto cleanup = [&]() {
        if (plan->d_batches) cudaFree(plan->d_batches);
        if (plan->d_items) cudaFree(plan->d_items);
        if (plan->d_counts) cudaFree(plan->d_counts);
        if (plan->d_results) cudaFree(plan->d_results);
        if (plan->d_extents) cudaFree(plan->d_extents);
        if (plan->d_error_summary) cudaFree(plan->d_error_summary);
        if (plan->h_extents_pinned) cudaFreeHost(plan->h_extents_pinned);
        if (plan->h_counts_pinned) cudaFreeHost(plan->h_counts_pinned);
        if (plan->h_error_summary_pinned) cudaFreeHost(plan->h_error_summary_pinned);
    };

    if ((cerr = cudaMalloc(&plan->d_batches, num_links * sizeof(BridgeIoBatch))) != cudaSuccess ||
        (cerr = cudaMalloc(&plan->d_items, total_reqs * sizeof(BridgeIoRequest))) != cudaSuccess ||
        (cerr = cudaMalloc(&plan->d_counts, num_links * sizeof(uint32_t))) != cudaSuccess ||
        (cerr = cudaMalloc(&plan->d_results, total_reqs * sizeof(BridgeIoStatus))) != cudaSuccess ||
        (cerr = cudaMalloc(&plan->d_extents, max_extents * sizeof(BridgeExtentOp))) != cudaSuccess ||
        (cerr = cudaMalloc(&plan->d_error_summary, 2 * sizeof(uint32_t))) != cudaSuccess ||
        (cerr = cudaMallocHost(&plan->h_extents_pinned, max_extents * sizeof(BridgeExtentOp))) != cudaSuccess ||
        (cerr = cudaMallocHost(&plan->h_counts_pinned, num_links * sizeof(uint32_t))) != cudaSuccess ||
        (cerr = cudaMallocHost(&plan->h_error_summary_pinned, 2 * sizeof(uint32_t))) != cudaSuccess) {
        cleanup();
        return cuda_err_to_errno(cerr);
    }

    std::vector<BridgeIoBatch> host_batches(num_links);
    for (uint32_t i = 0; i < num_links; ++i) {
        auto* lk = static_cast<BridgeLink*>(links_raw[i]);
        if (!lk || lk->lifecycle != BridgeLinkLifecycle::Ready) {
            cleanup();
            return -EINVAL;
        }
        plan->links[i] = lk;
        host_batches[i].link = mflashkv_bridge_get_device_link(lk);
        host_batches[i].requests.items = plan->d_items + size_t(i) * max_requests_per_link;
        host_batches[i].requests.count = plan->d_counts + i;
        host_batches[i].requests.capacity = max_requests_per_link;
        host_batches[i].results = plan->d_results + size_t(i) * max_requests_per_link;
    }

    cerr = cudaMemcpy(plan->d_batches, host_batches.data(), num_links * sizeof(BridgeIoBatch), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        cleanup();
        return cuda_err_to_errno(cerr);
    }
    cerr = cudaMemset(plan->d_counts, 0, num_links * sizeof(uint32_t));
    if (cerr != cudaSuccess) {
        cleanup();
        return cuda_err_to_errno(cerr);
    }

    *out_plan = plan.release();
    return 0;
}

int mflashkv_bridge_destroy_plan(void* plan_raw) {
    if (!plan_raw) return 0;
    auto* plan = static_cast<BridgeBatchPlan*>(plan_raw);
    if (plan->read_graph_exec) cudaGraphExecDestroy(plan->read_graph_exec);
    if (plan->read_graph) cudaGraphDestroy(plan->read_graph);
    if (plan->write_graph_exec) cudaGraphExecDestroy(plan->write_graph_exec);
    if (plan->write_graph) cudaGraphDestroy(plan->write_graph);
    if (plan->d_batches) cudaFree(plan->d_batches);
    if (plan->d_items) cudaFree(plan->d_items);
    if (plan->d_counts) cudaFree(plan->d_counts);
    if (plan->d_results) cudaFree(plan->d_results);
    if (plan->d_extents) cudaFree(plan->d_extents);
    if (plan->d_error_summary) cudaFree(plan->d_error_summary);
    if (plan->h_extents_pinned) cudaFreeHost(plan->h_extents_pinned);
    if (plan->h_counts_pinned) cudaFreeHost(plan->h_counts_pinned);
    if (plan->h_error_summary_pinned) cudaFreeHost(plan->h_error_summary_pinned);
    delete plan;
    return 0;
}

int mflashkv_bridge_plan_prepare_extents(
    void* plan_raw,
    const BridgeExtentOp* host_extents,
    uint32_t num_extents,
    const uint32_t* host_link_counts,
    void* cuda_stream) {
    if (!plan_raw || !host_link_counts) return -EINVAL;
    auto* plan = static_cast<BridgeBatchPlan*>(plan_raw);
    if (num_extents > plan->max_extents) return -EINVAL;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    for (uint32_t i = 0; i < plan->num_links; ++i) {
        if (host_link_counts[i] > plan->max_requests_per_link) return -EINVAL;
        plan->h_counts_pinned[i] = host_link_counts[i];
    }

    cudaError_t cerr = cudaMemcpyAsync(
        plan->d_counts,
        plan->h_counts_pinned,
        plan->num_links * sizeof(uint32_t),
        cudaMemcpyHostToDevice,
        stream);
    if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);

    if (num_extents > 0) {
        if (!host_extents) return -EINVAL;
        std::memcpy(plan->h_extents_pinned, host_extents, num_extents * sizeof(BridgeExtentOp));
        cerr = cudaMemcpyAsync(
            plan->d_extents,
            plan->h_extents_pinned,
            num_extents * sizeof(BridgeExtentOp),
            cudaMemcpyHostToDevice,
            stream);
        if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);
        expand_extents_kernel<<<num_extents, 256, 0, stream>>>(
            plan->d_extents, num_extents, plan->d_items, plan->max_requests_per_link);
        cerr = cudaGetLastError();
        if (cerr != cudaSuccess) return cuda_err_to_errno(cerr);
    }
    return 0;
}

int mflashkv_bridge_plan_submit(void* plan_raw, uint32_t op, void* cuda_stream) {
    if (!plan_raw) return -EINVAL;
    auto* plan = static_cast<BridgeBatchPlan*>(plan_raw);
    return enqueue_submit_internal(
        plan->ctx,
        plan->d_batches,
        plan->num_links,
        reinterpret_cast<cudaStream_t>(cuda_stream),
        static_cast<BridgeOp>(op));
}

int mflashkv_bridge_plan_finish(void* plan_raw, uint32_t read_policy, void* cuda_stream) {
    if (!plan_raw) return -EINVAL;
    auto* plan = static_cast<BridgeBatchPlan*>(plan_raw);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    int rc = enqueue_finish_internal(
        plan->ctx,
        plan->d_batches,
        plan->num_links,
        stream,
        static_cast<BridgeReadPolicy>(read_policy));
    if (rc != 0) return rc;
    check_results_kernel<<<1, 256, 0, stream>>>(plan->d_batches, plan->num_links, plan->d_error_summary);
    rc = cuda_err_to_errno(cudaGetLastError());
    if (rc != 0) return rc;
    cudaError_t cerr = cudaMemcpyAsync(
        plan->h_error_summary_pinned,
        plan->d_error_summary,
        2 * sizeof(uint32_t),
        cudaMemcpyDeviceToHost,
        stream);
    return cuda_err_to_errno(cerr);
}

int mflashkv_bridge_plan_execute(
    void* plan_raw,
    uint32_t op,
    uint32_t read_policy,
    int use_cuda_graph,
    void* cuda_stream) {
    if (!plan_raw) return -EINVAL;
    auto* plan = static_cast<BridgeBatchPlan*>(plan_raw);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const auto bop = static_cast<BridgeOp>(op);
    const auto bpol = static_cast<BridgeReadPolicy>(read_policy);

    if (!use_cuda_graph) {
        int rc = mflashkv_bridge_plan_submit(plan_raw, op, cuda_stream);
        if (rc != 0) return rc;
        return mflashkv_bridge_plan_finish(plan_raw, read_policy, cuda_stream);
    }

    if (bop == BridgeOp::Read) {
        if (!plan->read_graph_exec || plan->read_graph_policy != read_policy) {
            if (plan->read_graph_exec) {
                cudaGraphExecDestroy(plan->read_graph_exec);
                plan->read_graph_exec = nullptr;
            }
            if (plan->read_graph) {
                cudaGraphDestroy(plan->read_graph);
                plan->read_graph = nullptr;
            }
            int rc = capture_plan_graph(plan, bop, bpol, stream, &plan->read_graph, &plan->read_graph_exec);
            if (rc != 0) return rc;
            plan->read_graph_policy = read_policy;
        }
        return cuda_err_to_errno(cudaGraphLaunch(plan->read_graph_exec, stream));
    } else if (bop == BridgeOp::Write) {
        if (!plan->write_graph_exec) {
            int rc = capture_plan_graph(plan, bop, bpol, stream, &plan->write_graph, &plan->write_graph_exec);
            if (rc != 0) return rc;
        }
        return cuda_err_to_errno(cudaGraphLaunch(plan->write_graph_exec, stream));
    }
    return -EINVAL;
}

int mflashkv_bridge_plan_get_error_summary(
    void* plan_raw,
    uint32_t* out_error_count,
    uint32_t* out_first_code) {
    if (!plan_raw || !out_error_count || !out_first_code) return -EINVAL;
    auto* plan = static_cast<BridgeBatchPlan*>(plan_raw);
    *out_error_count = plan->h_error_summary_pinned[0];
    *out_first_code = plan->h_error_summary_pinned[1];
    return 0;
}

} // extern "C"
