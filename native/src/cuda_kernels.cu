#include "simd_logit_ops.hpp"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>

namespace betterollama {

namespace {

struct MaxPair {
    float   val;
    int32_t idx;
};

__device__ __forceinline__ MaxPair warp_reduce_max(MaxPair v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float   other_val = __shfl_down_sync(0xffffffffu, v.val, offset);
        int32_t other_idx = __shfl_down_sync(0xffffffffu, v.idx, offset);
        if (other_val > v.val) {
            v.val = other_val;
            v.idx = other_idx;
        }
    }
    return v;
}

// Single-block high-occupancy 256-thread warp-shuffle reduction for 152k vocabulary logits.
__global__ void warp_argmax_prob_kernel(
    const float * __restrict__ logits,
    int32_t                    n_vocab,
    int32_t * __restrict__     out_token,
    float * __restrict__       out_prob) {

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_max;
    __shared__ int32_t s_best_idx;
    __shared__ float   s_sum[8];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    MaxPair local{-FLT_MAX, 0};
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float x = logits[i];
        if (x > local.val) {
            local.val = x;
            local.idx = i;
        }
    }

    local = warp_reduce_max(local);
    if (lane == 0) {
        s_val[wid] = local.val;
        s_idx[wid] = local.idx;
    }
    __syncthreads();

    if (wid == 0) {
        MaxPair block_best = (lane < 8) ? MaxPair{s_val[lane], s_idx[lane]} : MaxPair{-FLT_MAX, 0};
        block_best = warp_reduce_max(block_best);
        if (lane == 0) {
            s_max      = block_best.val;
            s_best_idx = block_best.idx;
        }
    }
    __syncthreads();

    const float max_val = s_max;
    float exp_sum = 0.0f;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float diff = logits[i] - max_val;
        if (diff > -20.0f) {
            exp_sum += __expf(diff);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        exp_sum += __shfl_down_sync(0xffffffffu, exp_sum, offset);
    }
    if (lane == 0) {
        s_sum[wid] = exp_sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) {
            total += s_sum[w];
        }
        *out_token = s_best_idx;
        *out_prob  = (total > 0.0f) ? (1.0f / total) : 1.0f;
    }
}

} // namespace

void cuda_launch_warp_argmax_prob(
    const float * d_logits,
    int32_t       n_vocab,
    int32_t *     d_out_token,
    float *       d_out_prob,
    void *        cuda_stream) {

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    warp_argmax_prob_kernel<<<1, 256, 0, stream>>>(d_logits, n_vocab, d_out_token, d_out_prob);
}

} // namespace betterollama
