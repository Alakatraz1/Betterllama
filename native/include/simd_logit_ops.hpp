#pragma once

#include <cstdint>

namespace betterollama {

struct GreedyTokenSample {
    int32_t token_id;
    float   max_logit;
    float   probability;
};

// Zero-allocation AVX2 + FMA3 single/two-pass logit scanner.
// Scans 152,064+ vocabulary logits in ~30 microseconds without heap allocations
// or O(V log K) struct sorting overhead.
GreedyTokenSample simd_greedy_argmax_with_prob(const float * logits, int32_t n_vocab) noexcept;

// Fast O(V) AVX2 argmax when probability confidence is not required (target greedy verify).
int32_t simd_fast_argmax(const float * logits, int32_t n_vocab) noexcept;

// Stochastic top-p / temperature sampler using compact thread-local scratch buffer.
GreedyTokenSample simd_temperature_sample(
    const float * logits,
    int32_t       n_vocab,
    float         temperature,
    float         top_p,
    uint64_t &    rng_state) noexcept;

#ifdef BETTEROLLAMA_HAS_CUDA
// Custom CUDA warp-shuffle argmax + softmax confidence kernel for device-resident logits.
void cuda_launch_warp_argmax_prob(
    const float * d_logits,
    int32_t       n_vocab,
    int32_t *     d_out_token,
    float *       d_out_prob,
    void *        cuda_stream);
#endif

} // namespace betterollama
