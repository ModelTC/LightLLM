#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

// Exact Algorithm 1: Strictly Causal FLAT-POST-ANCHOR + SMOOTHGATE (Top-K-Weight-Only)
// Supports E=384, K=6, W<=8, M<=128, MAX_WIN=32 in a single SM103 CUDA-Graph-safe block.
// Modes: 0 = SmoothGate (Prop 1), 1 = K-Flat (b=0 same A,R), 2 = D-Flat (C_t only), 3 = Euclid-Proj (Prop 2).
static constexpr int SG_MAX_E = 384;
static constexpr int SG_K = 6;
static constexpr int SG_MAX_W = 8;
static constexpr int SG_MAX_WIN = 24;
static constexpr int SG_MAX_M = 128;

__global__ void smoothgate_causal_select_kernel(
    int64_t* __restrict__ topk_ids,       // [M, 6] in-place
    float* __restrict__ topk_weights,     // [M, 6] in-place
    const int32_t* __restrict__ b_mtp_idx,// [M] (0 = Token-0 anchor, 1..W-1 = draft)
    int M,
    int E,
    float eps,
    int mode,
    int batch_pool)
{
    __shared__ int32_t s_win_id[SG_MAX_M];
    __shared__ int32_t s_first[SG_MAX_WIN][SG_MAX_E];
    __shared__ int32_t s_core_ids[SG_MAX_WIN][SG_MAX_W * SG_K];
    __shared__ int32_t s_batch_anchor[SG_MAX_E];
    __shared__ int32_t s_batch_anchor_list[SG_MAX_WIN * SG_K];
    __shared__ int32_t s_batch_anchor_cnt;
    __shared__ int32_t s_num_win;

    int tid = threadIdx.x;
    int bdim = blockDim.x;

    // 1. Thread 0 assigns window IDs across rows [0..M-1] (M <= 128 -> <100 cycles)
    if (tid == 0) {
        int cur_win = -1;
        int prev_mtp = -1;
        for (int r = 0; r < M; ++r) {
            int64_t id0 = topk_ids[r * SG_K];
            int32_t mtp = b_mtp_idx[r];
            if (id0 < 0 || id0 >= E) {
                s_win_id[r] = -1;
                prev_mtp = -1;
            } else {
                if (mtp == 0 || cur_win < 0 || mtp <= prev_mtp) {
                    cur_win++;
                }
                s_win_id[r] = (cur_win < SG_MAX_WIN) ? cur_win : -1;
                prev_mtp = mtp;
            }
        }
        s_num_win = min(cur_win + 1, SG_MAX_WIN);
        s_batch_anchor_cnt = 0;
    }
    __syncthreads();

    int nwin = s_num_win;
    if (nwin <= 0) return;

    // 2. Parallel init of ONLY active windows in shared tables
    const int total_first = nwin * SG_MAX_E;
    for (int i = tid; i < total_first; i += bdim) {
        s_first[i / SG_MAX_E][i % SG_MAX_E] = SG_MAX_W;
    }
    const int total_core = nwin * SG_MAX_W * SG_K;
    for (int i = tid; i < total_core; i += bdim) {
        s_core_ids[i / (SG_MAX_W * SG_K)][i % (SG_MAX_W * SG_K)] = -1;
    }
    if (batch_pool) {
        for (int e = tid; e < SG_MAX_E; e += bdim) {
            s_batch_anchor[e] = 0;
        }
    }
    __syncthreads();

    // Local register cache for row tid
    int64_t my_ids[SG_K];
    float my_w[SG_K];
    float my_p[SG_K];
    float my_st = 0.0f;
    int my_wid = -1;
    int my_t = 0;
    uint32_t my_cmask = 0u;

    // 3. Pass 1: native Token-0 & certified core C_t for t >= 1
    if (tid < M) {
        my_wid = s_win_id[tid];
        my_t = b_mtp_idx[tid];
        if (my_wid >= 0 && my_t >= 0 && my_t < SG_MAX_W) {
            float st = 0.0f;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                my_ids[u] = topk_ids[tid * SG_K + u];
                my_w[u] = topk_weights[tid * SG_K + u];
                if (my_ids[u] >= 0 && my_ids[u] < E && my_w[u] > 0.0f) {
                    st += my_w[u];
                } else {
                    my_w[u] = 0.0f;
                }
            }
            my_st = st;
            if (st > 0.0f) {
                float inv_st = 1.0f / st;
                #pragma unroll
                for (int u = 0; u < SG_K; ++u) {
                    my_p[u] = my_w[u] * inv_st;
                }
                if (my_t == 0) {
                    // Token-0 anchor: exact native routing unmodified!
                    my_cmask = 0x3Fu;
                    #pragma unroll
                    for (int u = 0; u < SG_K; ++u) {
                        int eid = (int)my_ids[u];
                        if (eid >= 0 && eid < E) {
                            atomicMin(&s_first[my_wid][eid], 0);
                            s_core_ids[my_wid][u] = eid;
                            if (batch_pool) {
                                int prev = atomicExch(&s_batch_anchor[eid], 1);
                                if (prev == 0) {
                                    int pos = atomicAdd(&s_batch_anchor_cnt, 1);
                                    if (pos < SG_MAX_WIN * SG_K) {
                                        s_batch_anchor_list[pos] = eid;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Sort slot indices 0..5 by p descending
                    int order[SG_K] = {0, 1, 2, 3, 4, 5};
                    #pragma unroll
                    for (int i = 1; i < SG_K; ++i) {
                        int key = order[i];
                        float kv = my_p[key];
                        int j = i - 1;
                        while (j >= 0 && my_p[order[j]] < kv) {
                            order[j + 1] = order[j];
                            --j;
                        }
                        order[j + 1] = key;
                    }
                    // Retain minimal slot set C_t with 1 - sum(C_t) <= eps (at least Top-1)
                    float acc = 0.0f;
                    uint32_t cmask = 0u;
                    #pragma unroll
                    for (int i = 0; i < SG_K; ++i) {
                        int slot = order[i];
                        cmask |= (1u << slot);
                        acc += my_p[slot];
                        int eid = (int)my_ids[slot];
                        if (eid >= 0 && eid < E) {
                            atomicMin(&s_first[my_wid][eid], my_t);
                            s_core_ids[my_wid][my_t * SG_K + i] = eid;
                        }
                        if (1.0f - acc <= eps + 1e-7f) {
                            break;
                        }
                    }
                    my_cmask = cmask;
                }
            }
        }
    }
    __syncthreads();

    // 4. Pass 2: Strictly causal reweighting for t >= 1
    if (tid < M && my_wid >= 0 && my_t >= 1 && my_t < SG_MAX_W && my_st > 0.0f) {
        if (mode == 2) {
            // D-Flat: keep ONLY C_t, renormalize onto C_t, drop rest to -1/0.0
            float kept = 0.0f;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (my_cmask & (1u << u)) kept += my_p[u];
            }
            float scale = (kept > 1e-12f) ? (my_st / kept) : my_st;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (my_cmask & (1u << u)) {
                    topk_ids[tid * SG_K + u] = my_ids[u];
                    topk_weights[tid * SG_K + u] = my_p[u] * scale;
                } else {
                    topk_ids[tid * SG_K + u] = -1;
                    topk_weights[tid * SG_K + u] = 0.0f;
                }
            }
            return;
        }

        // A_t = C_t U {u : first[I[t, u]] < t} (and batch anchors if batch_pool=1)
        uint32_t amask = my_cmask;
        #pragma unroll
        for (int u = 0; u < SG_K; ++u) {
            int eid = (int)my_ids[u];
            if (eid >= 0 && eid < E) {
                if (s_first[my_wid][eid] < my_t || (batch_pool && s_batch_anchor[eid])) {
                    amask |= (1u << u);
                }
            }
        }

        float kept = 0.0f;
        int n_ret = 0;
        #pragma unroll
        for (int u = 0; u < SG_K; ++u) {
            if (amask & (1u << u)) {
                kept += my_p[u];
                n_ret++;
            }
        }
        float d = 1.0f - kept;
        if (d <= 1e-7f || n_ret >= SG_K) {
            // All native experts retained: emit unchanged!
            return;
        }

        if (mode == 1) {
            // K-Flat (b=0, same A_t): renormalize onto A_t, drop rest to -1/0.0
            float scale = my_st / kept;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (amask & (1u << u)) {
                    topk_ids[tid * SG_K + u] = my_ids[u];
                    topk_weights[tid * SG_K + u] = my_p[u] * scale;
                } else {
                    topk_ids[tid * SG_K + u] = -1;
                    topk_weights[tid * SG_K + u] = 0.0f;
                }
            }
            return;
        }

        // Collect up to need = K - n_ret disjoint resident experts R_t by ascending first[e] < t
        int need = SG_K - n_ret;
        int reuse_ids[SG_K];
        int m = 0;

        for (int tau = 0; tau < my_t && m < need; ++tau) {
            #pragma unroll
            for (int slot = 0; slot < SG_K && m < need; ++slot) {
                int cand = s_core_ids[my_wid][tau * SG_K + slot];
                if (cand < 0 || s_first[my_wid][cand] != tau) continue;
                // Exclude native S_t
                bool in_s = false;
                #pragma unroll
                for (int u = 0; u < SG_K; ++u) {
                    if (my_ids[u] == (int64_t)cand) in_s = true;
                }
                if (in_s) continue;
                // Dedupe against already-collected reuse_ids
                bool dup = false;
                for (int k = 0; k < m; ++k) {
                    if (reuse_ids[k] == cand) dup = true;
                }
                if (!dup) {
                    reuse_ids[m++] = cand;
                }
            }
        }
        if (batch_pool && m < need) {
            int bcnt = min(s_batch_anchor_cnt, SG_MAX_WIN * SG_K);
            for (int i = 0; i < bcnt && m < need; ++i) {
                int cand = s_batch_anchor_list[i];
                bool in_s = false;
                #pragma unroll
                for (int u = 0; u < SG_K; ++u) {
                    if (my_ids[u] == (int64_t)cand) in_s = true;
                }
                if (in_s) continue;
                bool dup = false;
                for (int k = 0; k < m; ++k) {
                    if (reuse_ids[k] == cand) dup = true;
                }
                if (!dup) {
                    reuse_ids[m++] = cand;
                }
            }
        }

        // Emit reweighted (A_t, R_t)
        if (m == 0) {
            float scale = my_st / kept;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (amask & (1u << u)) {
                    topk_ids[tid * SG_K + u] = my_ids[u];
                    topk_weights[tid * SG_K + u] = my_p[u] * scale;
                } else {
                    topk_ids[tid * SG_K + u] = -1;
                    topk_weights[tid * SG_K + u] = 0.0f;
                }
            }
        } else if (mode == 0) {
            // Exact SmoothGate (Proposition 1): b*_unif = d * m / (m + n_eff)
            float inv_kept = 1.0f / kept;
            float sum_q2 = 0.0f;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (amask & (1u << u)) {
                    float qu = my_p[u] * inv_kept;
                    sum_q2 += qu * qu;
                }
            }
            float n_eff = 1.0f / fmaxf(sum_q2, 1e-12f);
            float mf = (float)m;
            float b_star = d * mf / (mf + n_eff);
            float ret_scale = (1.0f - b_star) * inv_kept * my_st;
            float reuse_w = (b_star / mf) * my_st;

            int r_idx = 0;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (amask & (1u << u)) {
                    topk_ids[tid * SG_K + u] = my_ids[u];
                    topk_weights[tid * SG_K + u] = my_p[u] * ret_scale;
                } else if (r_idx < m) {
                    topk_ids[tid * SG_K + u] = (int64_t)reuse_ids[r_idx++];
                    topk_weights[tid * SG_K + u] = reuse_w;
                } else {
                    topk_ids[tid * SG_K + u] = -1;
                    topk_weights[tid * SG_K + u] = 0.0f;
                }
            }
        } else {
            // Euclid-Proj (Proposition 2): w_i = p_i + d/(n+m), w_j = d/(n+m)
            float delta = d / (float)(n_ret + m);
            float reuse_w = delta * my_st;
            int r_idx = 0;
            #pragma unroll
            for (int u = 0; u < SG_K; ++u) {
                if (amask & (1u << u)) {
                    topk_ids[tid * SG_K + u] = my_ids[u];
                    topk_weights[tid * SG_K + u] = (my_p[u] + delta) * my_st;
                } else if (r_idx < m) {
                    topk_ids[tid * SG_K + u] = (int64_t)reuse_ids[r_idx++];
                    topk_weights[tid * SG_K + u] = reuse_w;
                } else {
                    topk_ids[tid * SG_K + u] = -1;
                    topk_weights[tid * SG_K + u] = 0.0f;
                }
            }
        }
    }
}

void smoothgate_causal_select(
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor b_mtp_idx,
    int64_t num_experts,
    double eps,
    int64_t mode,
    int64_t batch_pool)
{
    int M = (int)topk_ids.size(0);
    if (M <= 1 || M > SG_MAX_M || topk_ids.size(1) != SG_K || num_experts > SG_MAX_E) {
        return;
    }
    auto stream = at::cuda::getCurrentCUDAStream(topk_ids.device().index());
    smoothgate_causal_select_kernel<<<1, 128, 0, stream>>>(
        topk_ids.data_ptr<int64_t>(),
        topk_weights.data_ptr<float>(),
        b_mtp_idx.data_ptr<int32_t>(),
        M,
        (int)num_experts,
        (float)eps,
        (int)mode,
        (int)batch_pool);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("smoothgate_causal_select", &smoothgate_causal_select,
          "Causal FLAT-POST-ANCHOR + SmoothGate (Algorithm 1) SM103 CUDA-Graph selector");
}
