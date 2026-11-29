#pragma once

#include "gguf_fast_parser.hpp"
#include "linux_memory.hpp"
#include "planner.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_context;

namespace betterollama {

struct ChatMessage {
    std::string role;
    std::string content;
};

struct GenerationOptions {
    float                    temperature = 0.0f;
    float                    top_p       = 0.90f;
    int                      max_tokens  = 1024;
    std::vector<std::string> stop_sequences;
};

struct GenerationTimings {
    int    cached_prompt_tokens = 0;
    int    prompt_tokens        = 0;
    double prompt_ms            = 0.0;
    int    predicted_tokens     = 0;
    double predicted_ms         = 0.0;
    int    draft_proposed       = 0;
    int    draft_accepted       = 0;
    size_t hugepage_bytes       = 0;

    double tokens_per_sec() const noexcept {
        return (predicted_ms > 0.01) ? (predicted_tokens * 1000.0 / predicted_ms) : 0.0;
    }
    double prompt_tokens_per_sec() const noexcept {
        return (prompt_ms > 0.01) ? (prompt_tokens * 1000.0 / prompt_ms) : 0.0;
    }
};

// Zero-allocation O(1) 64-bit Rolling-Hash Token-ID Suffix Automaton.
// Maps 4-token suffixes `(t0, t1, t2, t3)` directly to up to 6 continuation token IDs
// in cache-aligned flat memory (<150 ns lookup, 0 heap allocations during decode).
class TokenSuffixAutomaton {
public:
    static constexpr size_t kTableSize = 32768; // Power of 2
    static constexpr int    kMaxCont   = 6;

    struct Slot {
        uint64_t key       = 0;
        int32_t  cont[kMaxCont]{};
        uint8_t  cont_len  = 0;
        bool     occupied  = false;
    };

    TokenSuffixAutomaton();
    void clear() noexcept;
    void ingest(const std::vector<int32_t> & tokens) noexcept;
    int  propose(const std::vector<int32_t> & history, int32_t * out_draft, int max_draft) const noexcept;

private:
    static uint64_t hash_4gram(int32_t a, int32_t b, int32_t c, int32_t d) noexcept;
    std::vector<Slot> table_;
};

class BareMetalEngine {
public:
    BareMetalEngine();
    ~BareMetalEngine();

    BareMetalEngine(const BareMetalEngine &) = delete;
    BareMetalEngine & operator=(const BareMetalEngine &) = delete;

    // Load or reuse active model with Closed-Loop OOM Auto-Heal + MADV_HUGEPAGE promotion.
    const ExecutionPlan & ensure_loaded(
        const std::string & model_identifier,
        const PlanOptions & opts           = PlanOptions{},
        const std::string & explicit_draft = "",
        double              keep_alive_sec = 300.0);

    bool unload(const std::string & match_model = "");
    bool is_loaded() const noexcept;

    // Stream tokens directly from C++ inference loop via `on_piece` without proxy hops.
    GenerationTimings generate_chat(
        const std::vector<ChatMessage> &              messages,
        const GenerationOptions &                     gen_opts,
        const std::function<bool(std::string_view)> & on_piece,
        double                                        keep_alive_sec = 300.0);

    std::string format_chat_prompt(const std::vector<ChatMessage> & messages) const;

    void touch_keep_alive(double keep_alive_sec);
    double expires_in_seconds() const noexcept;
    void check_idle_expiry();
    void maintain_residency() noexcept;

    std::optional<LocalModelRecord> active_record() const;
    std::optional<ExecutionPlan>    active_plan() const;

    uint64_t total_requests() const noexcept { return total_requests_.load(); }
    uint64_t total_tokens()   const noexcept { return total_tokens_.load(); }
    double   avg_tps()        const noexcept;
    uint64_t total_drafted()  const noexcept { return total_drafted_.load(); }
    uint64_t total_accepted() const noexcept { return total_accepted_.load(); }

private:
    struct Impl;
    std::unique_ptr<Impl> pimpl_;

    mutable std::recursive_mutex mutex_;
    std::atomic<int>             active_requests_{0};
    std::atomic<uint64_t>        total_requests_{0};
    std::atomic<uint64_t>        total_tokens_{0};
    std::atomic<uint64_t>        total_eval_us_{0};
    std::atomic<uint64_t>        total_drafted_{0};
    std::atomic<uint64_t>        total_accepted_{0};
};

} // namespace betterollama
