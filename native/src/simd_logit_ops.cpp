#include "simd_logit_ops.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace betterollama {

int32_t simd_fast_argmax(const float * logits, int32_t n_vocab) noexcept {
    if (n_vocab <= 0) {
        return 0;
    }

    int32_t best_idx = 0;
    float   best_val = logits[0];
    int32_t i        = 0;

#if defined(__AVX2__)
    if (n_vocab >= 32) {
        __m256  vmax = _mm256_loadu_ps(logits);
        __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i vcur = vidx;
        const __m256i vstep = _mm256_set1_epi32(8);

        for (i = 8; i + 8 <= n_vocab; i += 8) {
            vcur = _mm256_add_epi32(vcur, vstep);
            __m256 v = _mm256_loadu_ps(logits + i);
            __m256 mask = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, v, mask);
            vidx = _mm256_castps_si256(
                _mm256_blendv_ps(_mm256_castsi256_ps(vidx), _mm256_castsi256_ps(vcur), mask));
        }

        alignas(32) float   vals[8];
        alignas(32) int32_t idxs[8];
        _mm256_store_ps(vals, vmax);
        _mm256_store_si256(reinterpret_cast<__m256i *>(idxs), vidx);

        best_val = vals[0];
        best_idx = idxs[0];
        for (int k = 1; k < 8; ++k) {
            if (vals[k] > best_val || (vals[k] == best_val && idxs[k] < best_idx)) {
                best_val = vals[k];
                best_idx = idxs[k];
            }
        }
    }
#endif

    for (; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return best_idx;
}

#if defined(__AVX2__) && defined(__FMA__)
// Fast vectorized Schraudolph/polynomial exp(x) approximation on [-20, 0] (~1e-4 rel error)
// for microsecond softmax denominator summation across 152k vocabulary entries.
static inline __m256 avx2_fast_exp_neg(__m256 x) noexcept {
    const __m256 vlog2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 vc0    = _mm256_set1_ps(1.0f);
    const __m256 vc1    = _mm256_set1_ps(0.6931471805599453f);
    const __m256 vc2    = _mm256_set1_ps(0.2402265069591007f);
    const __m256 vc3    = _mm256_set1_ps(0.05550410866482158f);
    const __m256 vc4    = _mm256_set1_ps(0.009618129107628477f);

    __m256 t   = _mm256_mul_ps(x, vlog2e);
    __m256 ti  = _mm256_floor_ps(t);
    __m256 tf  = _mm256_sub_ps(t, ti);
    __m256 p   = _mm256_fmadd_ps(vc4, tf, vc3);
    p          = _mm256_fmadd_ps(p, tf, vc2);
    p          = _mm256_fmadd_ps(p, tf, vc1);
    p          = _mm256_fmadd_ps(p, tf, vc0);
    __m256i ei = _mm256_add_epi32(_mm256_cvtps_epi32(ti), _mm256_set1_epi32(127));
    ei         = _mm256_max_epi32(ei, _mm256_setzero_si256());
    __m256 pow2i = _mm256_castsi256_ps(_mm256_slli_epi32(ei, 23));
    return _mm256_mul_ps(p, pow2i);
}
#endif

GreedyTokenSample simd_greedy_argmax_with_prob(const float * logits, int32_t n_vocab) noexcept {
    const int32_t best_idx = simd_fast_argmax(logits, n_vocab);
    const float   max_val  = logits[best_idx];

    double sum_exp = 0.0;
    int32_t i = 0;

#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vmax   = _mm256_set1_ps(max_val);
    const __m256 vfloor = _mm256_set1_ps(-18.0f);
    __m256 vsum0 = _mm256_setzero_ps();
    __m256 vsum1 = _mm256_setzero_ps();

    for (; i + 16 <= n_vocab; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(logits + i), vmax);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(logits + i + 8), vmax);
        __m256 m0 = _mm256_cmp_ps(d0, vfloor, _CMP_GT_OQ);
        __m256 m1 = _mm256_cmp_ps(d1, vfloor, _CMP_GT_OQ);
        if (_mm256_movemask_ps(m0)) {
            __m256 e0 = avx2_fast_exp_neg(_mm256_max_ps(d0, vfloor));
            vsum0 = _mm256_add_ps(vsum0, _mm256_and_ps(e0, m0));
        }
        if (_mm256_movemask_ps(m1)) {
            __m256 e1 = avx2_fast_exp_neg(_mm256_max_ps(d1, vfloor));
            vsum1 = _mm256_add_ps(vsum1, _mm256_and_ps(e1, m1));
        }
    }
    __m256 vtot = _mm256_add_ps(vsum0, vsum1);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vtot);
    for (int k = 0; k < 8; ++k) {
        sum_exp += lanes[k];
    }
#endif

    for (; i < n_vocab; ++i) {
        float diff = logits[i] - max_val;
        if (diff > -18.0f) {
            sum_exp += std::exp(diff);
        }
    }

    const float prob = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 1.0f;
    return GreedyTokenSample{best_idx, max_val, prob};
}

static inline float next_uniform01(uint64_t & state) noexcept {
    // xorshift64*
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    uint64_t res = state * 2685821657736338717ULL;
    return static_cast<float>((res >> 40) * (1.0 / 16777216.0));
}

GreedyTokenSample simd_temperature_sample(
    const float * logits,
    int32_t       n_vocab,
    float         temperature,
    float         top_p,
    uint64_t &    rng_state) noexcept {

    if (temperature <= 1e-5f) {
        return simd_greedy_argmax_with_prob(logits, n_vocab);
    }

    const int32_t best_idx = simd_fast_argmax(logits, n_vocab);
    const float   max_val  = logits[best_idx];
    const float   inv_temp = 1.0f / temperature;
    const float   cutoff   = -14.0f * temperature; // exp(-14) < 1e-6: prune negligible tail before sort!

    struct Cand {
        float   prob;
        int32_t id;
    };
    thread_local std::vector<Cand> cands;
    cands.clear();
    if (cands.capacity() < 512) {
        cands.reserve(512);
    }

    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        float diff = logits[i] - max_val;
        if (diff >= cutoff) {
            float p = std::exp(diff * inv_temp);
            cands.push_back(Cand{p, i});
            sum += p;
        }
    }

    if (cands.empty() || sum <= 0.0) {
        return GreedyTokenSample{best_idx, max_val, 1.0f};
    }

    std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
        return a.prob > b.prob;
    });

    const float inv_sum = static_cast<float>(1.0 / sum);
    float cum = 0.0f;
    size_t keep = 0;
    for (; keep < cands.size(); ++keep) {
        cands[keep].prob *= inv_sum;
        cum += cands[keep].prob;
        if (cum >= top_p) {
            ++keep;
            break;
        }
    }
    if (keep == 0) {
        keep = 1;
    }

    const float r = next_uniform01(rng_state) * cum;
    float acc = 0.0f;
    for (size_t k = 0; k < keep; ++k) {
        acc += cands[k].prob;
        if (r <= acc) {
            return GreedyTokenSample{cands[k].id, logits[cands[k].id], cands[k].prob / cum};
        }
    }
    return GreedyTokenSample{cands[0].id, logits[cands[0].id], cands[0].prob / cum};
}

} // namespace betterollama
