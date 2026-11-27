// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_runtime.h>

namespace {
constexpr int kTileKeys = 64;
constexpr int kRequestCost = 5;
constexpr int kPlanInts = 8;

// This V4.1-only planner keeps the split allocation contract of FlashMLA.
// Specializing the sparse lengths lets the device avoid generic dense logic.
template<bool Extra>
__global__ __launch_bounds__(32) void plan(const int* swa, const int* extra, int* descriptors,
                                           int* out_splits, int rows, int parts) {
    extern __shared__ int scratch[];
    int* blocks = scratch;
    int* splits = scratch + rows;
    const int lane = threadIdx.x;
    int total = 0;
    for (int row = lane; row < rows; row += 32) {
        int count = (max(1, swa[row]) + kTileKeys - 1) / kTileKeys;
        if constexpr (Extra) count += (extra[row] + kTileKeys - 1) / kTileKeys;
        blocks[row] = count;
        total += count + kRequestCost;
    }
    for (int mask = 16; mask > 0; mask >>= 1)
        total += __shfl_xor_sync(0xffffffff, total, mask);
    __syncwarp();

    if (lane == 0) {
        const int budget = (total + parts - 1) / parts + kRequestCost;
        int request = 0, block = 0, split = 0, prior = 0;
        splits[0] = 0;
        for (int part = 0; part < parts; ++part) {
            const int first_request = request;
            const int first_block = block;
            const int first_split = split;
            int budget_left = budget;
            while (request < rows && budget_left > kRequestCost) {
                const int remaining = blocks[request] - block;
                const int available = budget_left - kRequestCost;
                if (available < remaining) {
                    block += available;
                    ++split;
                    break;
                }
                budget_left = available - remaining;
                prior += split + 1;
                splits[++request] = prior;
                block = 0;
                split = 0;
            }
            const int last_request = block ? request : request - 1;
            const int last_block = block ? block : last_request >= 0 ? blocks[last_request] : 0;
            bool first_cut = first_block != 0;
            bool last_cut = block != 0;
            if (first_request == last_request) first_cut = last_cut = (first_cut || last_cut);
            int* const dst = descriptors + part * kPlanInts;
            dst[0] = first_request;
            dst[1] = last_request;
            dst[2] = first_block;
            dst[3] = last_block;
            dst[4] = first_split;
            dst[5] = first_cut;
            dst[6] = last_cut;
            dst[7] = 0;
        }
    }
    __syncwarp();
    for (int row = lane; row <= rows; row += 32) out_splits[row] = splits[row];
}
}

void plan_v41_sparse_decode(const torch::Tensor& swa_lengths, const torch::Tensor& extra_lengths,
                            torch::Tensor descriptors, torch::Tensor splits, bool has_extra) {
    const int rows = swa_lengths.numel();
    const int parts = descriptors.size(0);
    const int shared_bytes = (2 * rows + 1) * sizeof(int);
    const auto stream = at::cuda::getCurrentCUDAStream(swa_lengths.get_device());
    if (has_extra) {
        plan<true><<<1, 32, shared_bytes, stream>>>(swa_lengths.data_ptr<int>(), extra_lengths.data_ptr<int>(),
                                                   descriptors.data_ptr<int>(), splits.data_ptr<int>(), rows, parts);
    } else {
        plan<false><<<1, 32, shared_bytes, stream>>>(swa_lengths.data_ptr<int>(), nullptr,
                                                    descriptors.data_ptr<int>(), splits.data_ptr<int>(), rows, parts);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("plan", &plan_v41_sparse_decode);
}
