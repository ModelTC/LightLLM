// Copyright 2026 LightLLM Team
// SPDX-License-Identifier: Apache-2.0
//
// DeepSeek-V4 / V4.1 EPLB top-k.  The warp-per-row selection follows the public
// Apache-2.0 vLLM topk_softplus_sqrt CUDA implementation, specialized to the
// DSV4 / DSV4.1 fp32 route (supporting up to 512 routed experts, e.g. 256 and
// 384), extended with multimodal bias_vl, valid_rows masking, and fused EPLB
// replica mapping + load counting.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int kMaxExperts = 512;
constexpr int kSmallBatchMaxTokens = 512;
constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ float score(float x) {
  const float s = sqrtf(fmaxf(x, 0.f) + logf(1.f + expf(-fabsf(x))));
  return isnan(s) ? 0.f : s;
}

__device__ __forceinline__ bool better(float value, int id, float other_value, int other_id) {
  return value > other_value || (value == other_value && id < other_id);
}

template <int kItemsPerLane>
__device__ __forceinline__ void select_dense_topk(
    const float* __restrict__ row, const float* __restrict__ active_bias, int lane, int num_experts, int topk,
    int (&selected)[8], float (&selected_score)[8]) {
  float local_score[kItemsPerLane];
  float local_choice[kItemsPerLane];
  uint32_t active_mask = 0u;
  #pragma unroll
  for (int j = 0; j < kItemsPerLane; ++j) {
    const int id = lane + j * 32;
    if (id < num_experts) {
      const float s = score(row[id]);
      const float c = s + active_bias[id];
      local_score[j] = s;
      local_choice[j] = isnan(c) ? -INFINITY : c;
      active_mask |= (1u << j);
    } else {
      local_score[j] = 0.f;
      local_choice[j] = -INFINITY;
    }
  }
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k >= topk) break;
    float best = -INFINITY;
    float best_score = 0.f;
    int best_id = num_experts;
    #pragma unroll
    for (int j = 0; j < kItemsPerLane; ++j) {
      if (active_mask & (1u << j)) {
        const int id = lane + j * 32;
        const float c = local_choice[j];
        if (better(c, id, best, best_id)) {
          best = c;
          best_score = local_score[j];
          best_id = id;
        }
      }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(kMask, best, offset);
      const float other_score = __shfl_down_sync(kMask, best_score, offset);
      const int other_id = __shfl_down_sync(kMask, best_id, offset);
      if (lane + offset < 32 && better(other, other_id, best, best_id)) {
        best = other;
        best_score = other_score;
        best_id = other_id;
      }
    }
    if (lane == 0) {
      selected[k] = best_id;
      selected_score[k] = best_score;
    }
    if (k + 1 < topk) {
      best_id = __shfl_sync(kMask, best_id, 0);
      if (best_id < num_experts && (best_id & 31) == lane) {
        active_mask &= ~(1u << (best_id >> 5));
      }
    }
  }
}

template <bool IsHash, bool HasVisionBias, int kItemsPerLane, int kWarps>
__global__ void moe_topk_eplb_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const float* __restrict__ bias_vl, const int64_t* __restrict__ input_ids,
    const int64_t* __restrict__ tid2eid, const bool* __restrict__ valid_rows,
    float* __restrict__ weights, int64_t* __restrict__ physical_ids,
    int64_t* __restrict__ logical_ids, const int32_t* __restrict__ logical_to_physical,
    const int32_t* __restrict__ replica_count, int64_t* __restrict__ counter,
    int64_t sample_index, int64_t image_token_start, int tokens, int num_experts, int topk,
    int map_slots, int counter_experts, bool record_load, float routed_scaling_factor) {
  const int lane = threadIdx.x & 31;
  const int token = kWarps == 1 ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) * kWarps + (threadIdx.x >> 5));
  if (token >= tokens) return;

  const int64_t out_offset = static_cast<int64_t>(token) * topk;
  if (valid_rows != nullptr && !valid_rows[token]) {
    if (lane == 0) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k >= topk) break;
        weights[out_offset + k] = 0.f;
        physical_ids[out_offset + k] = -1;
        if (logical_ids != nullptr) logical_ids[out_offset + k] = -1;
      }
    }
    return;
  }

  const float* row = logits + static_cast<int64_t>(token) * num_experts;
  int selected[8];
  float selected_score[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    selected[i] = -1;
    selected_score[i] = 0.f;
  }

  if constexpr (IsHash && !HasVisionBias) {
    if (lane == 0) {
      const int64_t input = input_ids[token];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k >= topk) break;
        const int id = static_cast<int>(tid2eid[input * topk + k]);
        selected[k] = id;
        selected_score[k] = score(row[id]);
      }
    }
  } else if constexpr (IsHash && HasVisionBias) {
    const int64_t input = input_ids[token];
    if (input >= image_token_start) {
      select_dense_topk<kItemsPerLane>(row, bias_vl, lane, num_experts, topk, selected, selected_score);
    } else if (lane == 0) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k >= topk) break;
        const int id = static_cast<int>(tid2eid[input * topk + k]);
        selected[k] = id;
        selected_score[k] = score(row[id]);
      }
    }
  } else {
    const float* active_bias = bias;
    if constexpr (HasVisionBias) {
      if (input_ids[token] >= image_token_start) {
        active_bias = bias_vl;
      }
    }
    select_dense_topk<kItemsPerLane>(row, active_bias, lane, num_experts, topk, selected, selected_score);
  }

  if (lane == 0) {
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k < topk) sum += selected_score[k];
    }
    const float denom = sum > 0.f ? sum : 1.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k >= topk) break;
      const int id = selected[k];
      uint32_t replica = 0;
      if (tokens > 1 && map_slots > 1) {
        const uint32_t rc = static_cast<uint32_t>(replica_count[id]);
        if (rc > 1u) {
          const uint32_t token_hash = static_cast<uint32_t>(token) * 2654435769u;
          const uint32_t expert_hash = static_cast<uint32_t>(id) * 2246822519u;
          replica = (token_hash + expert_hash) % rc;
        }
      }
      weights[out_offset + k] = selected_score[k] * routed_scaling_factor / denom;
      physical_ids[out_offset + k] = logical_to_physical[static_cast<int64_t>(id) * map_slots + replica];
      if (logical_ids != nullptr) logical_ids[out_offset + k] = id;
      if (record_load) {
        atomicAdd(
            reinterpret_cast<unsigned long long*>(counter + sample_index * counter_experts + id),
            1ULL);
      }
    }
  }
}

template <bool IsHash, bool HasVisionBias, int kItemsPerLane>
void launch(const torch::Tensor& logits, const float* bias_ptr, const float* bias_vl_ptr,
            const int64_t* input_ids_ptr, const int64_t* tid2eid_ptr, const bool* valid_rows_ptr,
            const torch::Tensor& weights, const torch::Tensor& physical_ids, int64_t* logical_ids_ptr,
            const torch::Tensor& logical_to_physical, const torch::Tensor& replica_count,
            const torch::Tensor& counter, int64_t sample_index, int64_t image_token_start,
            bool record_load, float routed_scaling_factor) {
  const int tokens = logits.size(0);
  const int num_experts = logits.size(1);
  const int topk = weights.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (tokens <= kSmallBatchMaxTokens) {
    moe_topk_eplb_kernel<IsHash, HasVisionBias, kItemsPerLane, 1>
        <<< tokens, 32, 0, stream >>>(
            logits.data_ptr<float>(), bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
            weights.data_ptr<float>(), physical_ids.data_ptr<int64_t>(), logical_ids_ptr,
            logical_to_physical.data_ptr<int32_t>(), replica_count.data_ptr<int32_t>(),
            counter.data_ptr<int64_t>(), sample_index, image_token_start, tokens, num_experts, topk,
            logical_to_physical.size(1), counter.size(1), record_load, routed_scaling_factor);
  } else {
    constexpr int kLargeWarps = 4;
    moe_topk_eplb_kernel<IsHash, HasVisionBias, kItemsPerLane, kLargeWarps>
        <<< (tokens + kLargeWarps - 1) / kLargeWarps, kLargeWarps * 32, 0, stream >>>(
            logits.data_ptr<float>(), bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
            weights.data_ptr<float>(), physical_ids.data_ptr<int64_t>(), logical_ids_ptr,
            logical_to_physical.data_ptr<int32_t>(), replica_count.data_ptr<int32_t>(),
            counter.data_ptr<int64_t>(), sample_index, image_token_start, tokens, num_experts, topk,
            logical_to_physical.size(1), counter.size(1), record_load, routed_scaling_factor);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool IsHash, bool HasVisionBias>
void dispatch_experts(const torch::Tensor& logits, const float* bias_ptr, const float* bias_vl_ptr,
                      const int64_t* input_ids_ptr, const int64_t* tid2eid_ptr, const bool* valid_rows_ptr,
                      const torch::Tensor& weights, const torch::Tensor& physical_ids, int64_t* logical_ids_ptr,
                      const torch::Tensor& logical_to_physical, const torch::Tensor& replica_count,
                      const torch::Tensor& counter, int64_t sample_index, int64_t image_token_start,
                      bool record_load, float routed_scaling_factor) {
  const int64_t num_experts = logits.size(1);
  if (num_experts <= 256) {
    launch<IsHash, HasVisionBias, 8>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                                     weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                                     counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  } else if (num_experts <= 384) {
    launch<IsHash, HasVisionBias, 12>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                                      weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                                      counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  } else {
    launch<IsHash, HasVisionBias, 16>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                                      weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                                      counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  }
}
}  // namespace

void moe_topk_eplb(torch::Tensor logits, c10::optional<torch::Tensor> bias,
                   c10::optional<torch::Tensor> bias_vl, c10::optional<torch::Tensor> input_ids,
                   c10::optional<torch::Tensor> tid2eid, c10::optional<torch::Tensor> valid_rows,
                   torch::Tensor weights, torch::Tensor physical_ids,
                   c10::optional<torch::Tensor> logical_ids, torch::Tensor logical_to_physical,
                   torch::Tensor replica_count, torch::Tensor counter, int64_t sample_index,
                   int64_t image_token_start, bool record_load, float routed_scaling_factor) {
  const auto check = [&](const torch::Tensor& tensor, const char* name, torch::ScalarType dtype) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
    TORCH_CHECK(tensor.device() == logits.device(), name, " must share logits device");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has unexpected dtype");
  };
  check(logits, "logits", torch::kFloat);
  check(weights, "weights", torch::kFloat);
  check(physical_ids, "physical_ids", torch::kLong);
  check(logical_to_physical, "logical_to_physical", torch::kInt);
  check(replica_count, "replica_count", torch::kInt);
  check(counter, "counter", torch::kLong);
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) >= 1 && logits.size(1) <= kMaxExperts,
              "logits must be [M, E] with 1 <= E <= 512");
  const int64_t tokens = logits.size(0);
  const int64_t num_experts = logits.size(1);
  const int64_t topk = weights.size(1);
  TORCH_CHECK(topk >= 1 && topk <= 8 && topk <= num_experts, "topk must be in [1, min(8, num_experts)]");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == tokens, "weights must be [M, K]");
  TORCH_CHECK(physical_ids.sizes() == weights.sizes(), "physical_ids must be [M, K]");
  TORCH_CHECK(logical_to_physical.dim() == 2 && logical_to_physical.size(0) == num_experts &&
                  logical_to_physical.size(1) > 0,
              "logical_to_physical must be [E, map_slots]");
  TORCH_CHECK(replica_count.dim() == 1 && replica_count.size(0) == num_experts, "replica_count must be [E]");
  TORCH_CHECK(counter.dim() == 2 && counter.size(0) > 0 && counter.size(1) == num_experts,
              "counter must be [rows, E]");
  TORCH_CHECK(sample_index >= 0 && sample_index < counter.size(0), "sample_index outside counter rows");

  const bool is_hash = tid2eid.has_value();
  const bool has_vision_bias = bias_vl.has_value();

  const float* bias_ptr = nullptr;
  const float* bias_vl_ptr = nullptr;
  const int64_t* input_ids_ptr = nullptr;
  const int64_t* tid2eid_ptr = nullptr;
  const bool* valid_rows_ptr = nullptr;
  int64_t* logical_ids_ptr = nullptr;

  if (is_hash) {
    check(*tid2eid, "tid2eid", torch::kLong);
    TORCH_CHECK(tid2eid->dim() == 2 && tid2eid->size(1) == topk, "tid2eid must be [vocab, K]");
    tid2eid_ptr = tid2eid->data_ptr<int64_t>();
  } else {
    TORCH_CHECK(bias.has_value(), "bias is required when tid2eid is not provided");
    check(*bias, "bias", torch::kFloat);
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == num_experts, "bias must be [E]");
    bias_ptr = bias->data_ptr<float>();
  }
  if (has_vision_bias) {
    check(*bias_vl, "bias_vl", torch::kFloat);
    TORCH_CHECK(bias_vl->dim() == 1 && bias_vl->size(0) == num_experts, "bias_vl must be [E]");
    bias_vl_ptr = bias_vl->data_ptr<float>();
  }
  if (is_hash || has_vision_bias) {
    TORCH_CHECK(input_ids.has_value(), "input_ids is required for hash or vision routing");
    check(*input_ids, "input_ids", torch::kLong);
    TORCH_CHECK(input_ids->dim() == 1 && input_ids->size(0) == tokens, "input_ids must be [M]");
    input_ids_ptr = input_ids->data_ptr<int64_t>();
  }
  if (valid_rows.has_value()) {
    check(*valid_rows, "valid_rows", torch::kBool);
    TORCH_CHECK(valid_rows->dim() == 1 && valid_rows->size(0) == tokens, "valid_rows must be [M]");
    valid_rows_ptr = valid_rows->data_ptr<bool>();
  }
  if (logical_ids.has_value()) {
    check(*logical_ids, "logical_ids", torch::kLong);
    TORCH_CHECK(logical_ids->sizes() == weights.sizes(), "logical_ids must be [M, K]");
    logical_ids_ptr = logical_ids->data_ptr<int64_t>();
  }

  c10::cuda::CUDAGuard guard(logits.device());
  if (is_hash && !has_vision_bias) {
    launch<true, false, 1>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                           weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                           counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  } else if (is_hash) {
    dispatch_experts<true, true>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                                 weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                                 counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  } else if (has_vision_bias) {
    dispatch_experts<false, true>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                                  weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                                  counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  } else {
    dispatch_experts<false, false>(logits, bias_ptr, bias_vl_ptr, input_ids_ptr, tid2eid_ptr, valid_rows_ptr,
                                   weights, physical_ids, logical_ids_ptr, logical_to_physical, replica_count,
                                   counter, sample_index, image_token_start, record_load, routed_scaling_factor);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("moe_topk_eplb", &moe_topk_eplb); }
