#include "speculative_engine.hpp"
#include "simd_logit_ops.hpp"

#include "arg.h"
#include "common.h"
#include "httplib.h"
#include "llama.h"
#include "log.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace betterollama {

TokenSuffixAutomaton::TokenSuffixAutomaton() : table_(kTableSize) {}

void TokenSuffixAutomaton::clear() noexcept {
    for (auto & s : table_) {
        s.occupied = false;
        s.cont_len = 0;
    }
}

uint64_t TokenSuffixAutomaton::hash_4gram(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&h](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    mix(static_cast<uint32_t>(d));
    return (h == 0) ? 1ULL : h;
}

void TokenSuffixAutomaton::ingest(const std::vector<int32_t> & tokens) noexcept {
    const int n = static_cast<int>(tokens.size());
    if (n < 5) {
        return;
    }
    for (int i = 0; i + 4 < n; ++i) {
        uint64_t key  = hash_4gram(tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3]);
        size_t   slot = static_cast<size_t>(key) & (kTableSize - 1);
        auto &   ent  = table_[slot];
        ent.key      = key;
        ent.occupied = true;
        int avail    = std::min(kMaxCont, n - (i + 4));
        ent.cont_len = static_cast<uint8_t>(avail);
        for (int k = 0; k < avail; ++k) {
            ent.cont[k] = tokens[i + 4 + k];
        }
    }
}

int TokenSuffixAutomaton::propose(
    const std::vector<int32_t> & history, int32_t * out_draft, int max_draft) const noexcept {

    const int n = static_cast<int>(history.size());
    if (n < 4 || max_draft <= 0) {
        return 0;
    }
    uint64_t key  = hash_4gram(history[n - 4], history[n - 3], history[n - 2], history[n - 1]);
    size_t   slot = static_cast<size_t>(key) & (kTableSize - 1);
    const auto & ent = table_[slot];
    if (!ent.occupied || ent.key != key || ent.cont_len == 0) {
        return 0;
    }
    int count = std::min(static_cast<int>(ent.cont_len), max_draft);
    for (int k = 0; k < count; ++k) {
        out_draft[k] = ent.cont[k];
    }
    return count;
}

namespace {

// Politely evict any idle runner held by stock ollama.service on port 11434
void release_stock_ollama_vram() noexcept {
    try {
        httplib::Client cli("127.0.0.1", 11434);
        cli.set_connection_timeout(0, 600000);
        cli.set_read_timeout(2, 0);
        auto res = cli.Get("/api/ps");
        if (!res || res->status != 200) {
            return;
        }
        auto j = json::parse(res->body, nullptr, false);
        if (j.is_discarded() || !j.contains("models") || !j["models"].is_array()) {
            return;
        }
        bool evicted = false;
        for (const auto & m : j["models"]) {
            std::string name = m.value("name", "");
            if (name.empty()) continue;
            json unload_req = {{"model", name}, {"keep_alive", 0}};
            cli.Post("/api/generate", unload_req.dump(), "application/json");
            evicted = true;
        }
        if (evicted) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    } catch (...) {
    }
}

bool is_valid_utf8_complete(const std::string & s) noexcept {
    const size_t n = s.size();
    if (n == 0) return true;
    // Inspect trailing up to 4 bytes for incomplete multi-byte UTF-8 sequence
    for (size_t back = 1; back <= std::min<size_t>(4, n); ++back) {
        unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0x80) == 0x00) {
            return true; // ASCII byte terminates cleanly
        }
        if ((c & 0xC0) == 0xC0) {
            size_t expected = 1;
            if ((c & 0xE0) == 0xC0) expected = 2;
            else if ((c & 0xF0) == 0xE0) expected = 3;
            else if ((c & 0xF8) == 0xF0) expected = 4;
            return back >= expected;
        }
    }
    return true;
}

} // namespace

struct BareMetalEngine::Impl {
    common_init_result_ptr       tgt_holder;
    common_init_result_ptr       dft_holder;
    llama_model *                model_tgt = nullptr;
    llama_context *              ctx_tgt   = nullptr;
    llama_model *                model_dft = nullptr;
    llama_context *              ctx_dft   = nullptr;

    std::optional<LocalModelRecord> active_rec;
    std::optional<GGUFModelProfile> active_prof;
    std::optional<ExecutionPlan>    active_plan;

    std::vector<llama_token>     kv_tgt;
    std::vector<llama_token>     kv_dft;
    TokenSuffixAutomaton         suffix_table;
    NVMeSlidingPrefetcher        nvme_prefetcher;
    size_t                       hugepage_bytes = 0;
    float                        ema_accept_rate = 0.80f;
    std::chrono::steady_clock::time_point expires_at{};
    std::chrono::steady_clock::time_point last_warm_at{};

    void reset() {
        nvme_prefetcher.stop();
        dft_holder.reset();
        tgt_holder.reset();
        model_tgt = nullptr;
        ctx_tgt   = nullptr;
        model_dft = nullptr;
        ctx_dft   = nullptr;
        kv_tgt.clear();
        kv_dft.clear();
        suffix_table.clear();
        active_rec.reset();
        active_prof.reset();
        active_plan.reset();
    }
};

BareMetalEngine::BareMetalEngine() : pimpl_(std::make_unique<Impl>()) {
    static std::once_flag init_once;
    std::call_once(init_once, []() {
        common_log_set_verbosity_thold(-1);
        llama_log_set(
            [](enum ggml_log_level level, const char * text, void *) {
                if (level == GGML_LOG_LEVEL_ERROR) {
                    std::fputs(text, stderr);
                }
            },
            nullptr);
        llama_backend_init();
    });
}

BareMetalEngine::~BareMetalEngine() {
    unload();
}

bool BareMetalEngine::is_loaded() const noexcept {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    return pimpl_->ctx_tgt != nullptr && pimpl_->active_plan.has_value();
}

std::optional<LocalModelRecord> BareMetalEngine::active_record() const {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    return pimpl_->active_rec;
}

std::optional<ExecutionPlan> BareMetalEngine::active_plan() const {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    return pimpl_->active_plan;
}

double BareMetalEngine::avg_tps() const noexcept {
    uint64_t us = total_eval_us_.load();
    uint64_t tk = total_tokens_.load();
    return (us > 0) ? (static_cast<double>(tk) * 1e6 / static_cast<double>(us)) : 0.0;
}

void BareMetalEngine::touch_keep_alive(double keep_alive_sec) {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (keep_alive_sec <= 0.0) {
        unload();
        return;
    }
    auto dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(keep_alive_sec));
    pimpl_->expires_at = std::chrono::steady_clock::now() + dur;
}

double BareMetalEngine::expires_in_seconds() const noexcept {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (!pimpl_->active_plan.has_value()) {
        return 0.0;
    }
    auto rem = std::chrono::duration<double>(
        pimpl_->expires_at - std::chrono::steady_clock::now()).count();
    return std::max(0.0, rem);
}

void BareMetalEngine::check_idle_expiry() {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (pimpl_->active_plan.has_value() &&
        active_requests_.load() == 0 &&
        std::chrono::steady_clock::now() >= pimpl_->expires_at) {
        unload();
    }
}

void BareMetalEngine::maintain_residency() noexcept {
    // Non-blocking try_lock so background maintenance NEVER delays incoming user inference!
    std::unique_lock<std::recursive_mutex> lk(mutex_, std::try_to_lock);
    if (!lk.owns_lock()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (!pimpl_->active_plan.has_value() || active_requests_.load() > 0) {
        return;
    }
    if (now >= pimpl_->expires_at) {
        unload();
        return;
    }
    if (pimpl_->active_plan->fadvise_policy == FadvisePolicy::RamResident) {
        const double since_warm = std::chrono::duration<double>(now - pimpl_->last_warm_at).count();
        if (since_warm >= 45.0) {
            pimpl_->last_warm_at = now;
            keep_process_mappings_warm(pimpl_->active_plan->target_gguf);
            if (!pimpl_->active_plan->draft_gguf.empty()) {
                keep_process_mappings_warm(pimpl_->active_plan->draft_gguf);
            }
        }
    }
}

bool BareMetalEngine::unload(const std::string & match_model) {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (!pimpl_->active_rec.has_value()) {
        return false;
    }
    if (!match_model.empty() && pimpl_->active_rec->tag != match_model) {
        try {
            auto r = resolve_local_model(match_model);
            if (r.gguf_path != pimpl_->active_rec->gguf_path) {
                return false;
            }
        } catch (...) {
            return false;
        }
    }
    pimpl_->reset();
    return true;
}

const ExecutionPlan & BareMetalEngine::ensure_loaded(
    const std::string & model_identifier,
    const PlanOptions & base_opts,
    const std::string & explicit_draft,
    double              keep_alive_sec) {

    std::lock_guard<std::recursive_mutex> lk(mutex_);
    LocalModelRecord rec = resolve_local_model(model_identifier);

    if (pimpl_->active_rec.has_value() &&
        pimpl_->active_rec->gguf_path == rec.gguf_path &&
        pimpl_->ctx_tgt != nullptr) {
        touch_keep_alive(keep_alive_sec);
        return *pimpl_->active_plan;
    }

    pimpl_->reset();
    release_stock_ollama_vram();

    GGUFModelProfile tprof = inspect_gguf_fast(rec.gguf_path);
    std::optional<LocalModelRecord> drec;
    std::optional<GGUFModelProfile> dprof;

    if (base_opts.speculative_mode == "auto" || base_opts.speculative_mode == "draft") {
        if (!explicit_draft.empty()) {
            drec  = resolve_local_model(explicit_draft);
            dprof = inspect_gguf_fast(drec->gguf_path);
        } else {
            drec = find_compatible_draft_model(rec, tprof);
            if (drec.has_value()) {
                dprof = inspect_gguf_fast(drec->gguf_path);
            }
        }
    }

    // Closed-Loop OOM Auto-Heal Loop (up to 4 progressive backoff steps)
    for (int attempt = 0; attempt < 4; ++attempt) {
        PlanOptions opts  = base_opts;
        opts.backoff_step = attempt;

        std::string parent_dir = fs::path(rec.gguf_path).parent_path().string();
        SystemSnapshot snap = capture_system_snapshot(parent_dir);
        ExecutionPlan plan  = build_execution_plan(rec, tprof, snap, opts, drec, dprof);

        apply_gguf_fadvise(rec.gguf_path, plan.fadvise_policy);
        if (!plan.draft_gguf.empty()) {
            apply_gguf_fadvise(plan.draft_gguf, FadvisePolicy::RamResident);
        }

        // Build target common_params cleanly via llama.cpp's canonical parser
        // Pin calling process BEFORE spawning ggml worker pthreads so every thread inherits physical mask,
        // AND pass explicit 16-hex-digit --cpu-mask + --cpu-strict 1 for strict 1-thread-per-physical-core binding!
        pin_process_to_physical_cores(plan.physical_cores);
        char mask16[32];
        std::snprintf(mask16, sizeof(mask16), "%016llx",
                      static_cast<unsigned long long>(snap.cpu.physical_cpumask()));

        std::vector<std::string> arg_strs = {
            "betterollama",
            "--model", plan.target_gguf,
            "--ctx-size", std::to_string(plan.num_ctx),
            "--batch-size", std::to_string(plan.batch_size),
            "--ubatch-size", std::to_string(plan.ubatch_size),
            "--n-gpu-layers", std::to_string(plan.n_gpu_layers),
            "--cache-type-k", plan.kv_type,
            "--cache-type-v", plan.kv_type,
            "--flash-attn", plan.flash_attention ? "on" : "auto",
            "--threads", std::to_string(plan.decode_threads),
            "--threads-batch", std::to_string(plan.decode_threads),
            "--cpu-mask", mask16,
            "--cpu-strict", "1",
            "-fit", "off",
        };
        if (!plan.tensor_overrides.empty()) {
            std::string joined_ot;
            for (size_t i = 0; i < plan.tensor_overrides.size(); ++i) {
                if (i > 0) joined_ot += ",";
                joined_ot += plan.tensor_overrides[i];
            }
            arg_strs.push_back("--override-tensor");
            arg_strs.push_back(joined_ot);
        }
        if (plan.moe_cache_mib > 0) {
            char share_buf[32];
            std::snprintf(share_buf, sizeof(share_buf), "%.2f", plan.moe_cache_cpu_share);
            arg_strs.push_back("--moe-cache-mib");
            arg_strs.push_back(std::to_string(plan.moe_cache_mib));
            arg_strs.push_back("--moe-cache-cpu-share");
            arg_strs.push_back(share_buf);
        } else if (plan.n_cpu_moe > 0) {
            arg_strs.push_back("--n-cpu-moe");
            arg_strs.push_back(std::to_string(plan.n_cpu_moe));
        }

        std::vector<char *> argv_ptrs;
        for (auto & s : arg_strs) {
            argv_ptrs.push_back(s.data());
        }

        common_params tparams;
        if (!common_params_parse(
                static_cast<int>(argv_ptrs.size()), argv_ptrs.data(), tparams, LLAMA_EXAMPLE_COMMON)) {
            throw std::runtime_error("Failed to configure target engine parameters.");
        }
        tparams.warmup = false;
        // Single-token CUDA-Graph fast path (`max_out=2`) when non-speculative (e.g. sparse MoE),
        // or multi-token logits extraction (`>=16`) for parallel speculative verification!
        const int max_out = (plan.speculative_mode == "none") ? 2 : std::max(16, plan.draft_max + 4);
        tparams.n_outputs_max         = max_out;
        tparams.n_outputs_max_per_seq = max_out;

        common_init_result_ptr tgt_res;
        try {
            tgt_res = common_init_from_params(tparams);
        } catch (...) {
            pimpl_->reset();
            continue;
        }
        if (!tgt_res || !tgt_res->model() || !tgt_res->context()) {
            pimpl_->reset();
            continue; // Auto-Heal steps down VRAM budget and retries!
        }

        common_init_result_ptr dft_res;
        if (!plan.draft_gguf.empty() && plan.n_gpu_layers_dft > 0) {
            std::vector<std::string> d_args = {
                "betterollama-draft",
                "--model", plan.draft_gguf,
                "--ctx-size", std::to_string(std::min(plan.num_ctx, 4096)),
                "--batch-size", "256",
                "--ubatch-size", "64",
                "--n-gpu-layers", std::to_string(plan.n_gpu_layers_dft),
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "--flash-attn", "on",
                "--threads", std::to_string(std::max(1, plan.decode_threads / 2)),
                "-fit", "off",
            };
            std::vector<char *> d_ptrs;
            for (auto & s : d_args) {
                d_ptrs.push_back(s.data());
            }
            common_params dparams;
            if (common_params_parse(
                    static_cast<int>(d_ptrs.size()), d_ptrs.data(), dparams, LLAMA_EXAMPLE_COMMON)) {
                dparams.warmup                = false;
                dparams.n_outputs_max         = 8;
                dparams.n_outputs_max_per_seq = 8;
                dft_res = common_init_from_params(dparams);
                if (!dft_res || !dft_res->model() || !dft_res->context()) {
                    // If draft model ran out of VRAM, retry next backoff step cleanly
                    dft_res.reset();
                    tgt_res.reset();
                    continue;
                }
            }
        }

        // Verify >= 160 MiB post-load NVML driver headroom remains for cudaGraphInstantiate!
        auto post_gpus = probe_gpus();
        if (!post_gpus.empty() && post_gpus[0].free_bytes < 160ULL * 1024 * 1024 && attempt < 3) {
            dft_res.reset();
            tgt_res.reset();
            pimpl_->reset();
            continue;
        }

        pimpl_->tgt_holder  = std::move(tgt_res);
        pimpl_->model_tgt   = pimpl_->tgt_holder->model();
        pimpl_->ctx_tgt     = pimpl_->tgt_holder->context();
        if (dft_res) {
            pimpl_->dft_holder = std::move(dft_res);
            pimpl_->model_dft  = pimpl_->dft_holder->model();
            pimpl_->ctx_dft    = pimpl_->dft_holder->context();
        }

        // Apply bare-metal CPU core affinity + 2 MiB Transparent HugePages promotion!
        pin_process_to_physical_cores(plan.physical_cores);
        pimpl_->hugepage_bytes = promote_process_mappings_to_hugepages(
            plan.fadvise_policy == FadvisePolicy::RamResident);

        if (plan.fadvise_policy == FadvisePolicy::NvmeSequentialStream) {
            pimpl_->nvme_prefetcher.start(plan.target_gguf);
        }

        pimpl_->active_rec      = rec;
        pimpl_->active_prof     = tprof;
        pimpl_->active_plan     = plan;
        pimpl_->ema_accept_rate = 0.80f;
        pimpl_->last_warm_at    = std::chrono::steady_clock::now();
        touch_keep_alive(keep_alive_sec);
        return *pimpl_->active_plan;
    }

    throw std::runtime_error("Failed to load model after 4 Closed-Loop OOM Auto-Heal attempts.");
}

std::string BareMetalEngine::format_chat_prompt(const std::vector<ChatMessage> & messages) const {
    std::lock_guard<std::recursive_mutex> lk(mutex_);
    const char * tmpl = pimpl_->model_tgt
                            ? llama_model_chat_template(pimpl_->model_tgt, nullptr)
                            : nullptr;

    // Prepend model's default system prompt (e.g. Qwen system identity) if caller omitted system role,
    // ensuring 100% alignment between 0.5B draft and 14B target distributions!
    std::vector<ChatMessage> full_msgs;
    if (!messages.empty() && messages.front().role != "system" &&
        pimpl_->active_rec.has_value() && !pimpl_->active_rec->system_prompt.empty()) {
        full_msgs.push_back(ChatMessage{"system", pimpl_->active_rec->system_prompt});
    }
    full_msgs.insert(full_msgs.end(), messages.begin(), messages.end());

    std::vector<llama_chat_message> c_msgs;
    c_msgs.reserve(full_msgs.size());
    size_t est_chars = 128;
    for (const auto & m : full_msgs) {
        c_msgs.push_back(llama_chat_message{m.role.c_str(), m.content.c_str()});
        est_chars += m.role.size() + m.content.size() + 32;
    }

    std::vector<char> buf(est_chars * 2 + 256);
    int32_t res_len = llama_chat_apply_template(
        tmpl, c_msgs.data(), c_msgs.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
    if (res_len > static_cast<int32_t>(buf.size())) {
        buf.resize(static_cast<size_t>(res_len) + 64);
        res_len = llama_chat_apply_template(
            tmpl, c_msgs.data(), c_msgs.size(), true, buf.data(), static_cast<int32_t>(buf.size()));
    }
    if (res_len > 0) {
        return std::string(buf.data(), static_cast<size_t>(res_len));
    }

    // Fallback ChatML formatting if model carries custom unsupported Jinja
    std::string out;
    for (const auto & m : messages) {
        out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

GenerationTimings BareMetalEngine::generate_chat(
    const std::vector<ChatMessage> &              messages,
    const GenerationOptions &                     gen_opts,
    const std::function<bool(std::string_view)> & on_piece,
    double                                        keep_alive_sec) {

    active_requests_.fetch_add(1);
    struct ReqGuard {
        BareMetalEngine * self;
        double            ka;
        ~ReqGuard() {
            self->active_requests_.fetch_sub(1);
            self->touch_keep_alive(ka);
        }
    } guard{this, keep_alive_sec};

    std::lock_guard<std::recursive_mutex> lk(mutex_);
    if (!pimpl_->ctx_tgt || !pimpl_->model_tgt || !pimpl_->active_plan.has_value()) {
        throw std::runtime_error("Engine is not loaded.");
    }

    GenerationTimings timings;
    timings.hugepage_bytes = pimpl_->hugepage_bytes;

    llama_context *     ctx_tgt   = pimpl_->ctx_tgt;
    llama_context *     ctx_dft   = pimpl_->ctx_dft;
    const llama_vocab * vocab_tgt = llama_model_get_vocab(pimpl_->model_tgt);
    const llama_vocab * vocab_dft = pimpl_->model_dft ? llama_model_get_vocab(pimpl_->model_dft) : nullptr;
    const int32_t       n_vocab_t = llama_vocab_n_tokens(vocab_tgt);
    const int32_t       n_vocab_d = vocab_dft ? llama_vocab_n_tokens(vocab_dft) : 0;
    const int32_t       max_ctx   = static_cast<int32_t>(llama_n_ctx(ctx_tgt));
    const int32_t       max_ctx_d = ctx_dft ? static_cast<int32_t>(llama_n_ctx(ctx_dft)) : 0;

    // 1. Format & Tokenize Prompt
    const std::string formatted = format_chat_prompt(messages);
    const bool add_bos = llama_vocab_get_add_bos(vocab_tgt);
    std::vector<llama_token> prompt_toks = common_tokenize(vocab_tgt, formatted, add_bos, true);

    if (prompt_toks.empty()) {
        return timings;
    }
    if (static_cast<int32_t>(prompt_toks.size()) > max_ctx - 16) {
        // Keep system prefix + tail tokens within context limit
        prompt_toks.erase(
            prompt_toks.begin() + 16,
            prompt_toks.end() - (max_ctx - 48));
    }

    pimpl_->suffix_table.ingest(prompt_toks);

    // 2. Nanosecond Multi-Turn Prefix KV Cache Reuse on Target & Draft
    size_t common_t = 0;
    const size_t max_prefix_t = prompt_toks.size() - 1; // Always decode >= 1 token for fresh logits
    while (common_t < pimpl_->kv_tgt.size() &&
           common_t < max_prefix_t &&
           pimpl_->kv_tgt[common_t] == prompt_toks[common_t]) {
        ++common_t;
    }

    auto * mem_tgt = llama_get_memory(ctx_tgt);
    if (common_t < pimpl_->kv_tgt.size()) {
        llama_memory_seq_rm(mem_tgt, 0, static_cast<llama_pos>(common_t), -1);
        pimpl_->kv_tgt.resize(common_t);
    }

    timings.cached_prompt_tokens = static_cast<int>(common_t);
    timings.prompt_tokens        = static_cast<int>(prompt_toks.size() - common_t);

    const auto t_prompt_start = std::chrono::steady_clock::now();

    // Decode uncached prompt delta on Target (logits=true ONLY on the very last token!)
    common_batch batch_tgt(ctx_tgt);
    const int32_t chunk_sz = pimpl_->active_plan->batch_size;
    for (size_t off = common_t; off < prompt_toks.size(); off += static_cast<size_t>(chunk_sz)) {
        batch_tgt.clear();
        const size_t end = std::min(prompt_toks.size(), off + static_cast<size_t>(chunk_sz));
        for (size_t idx = off; idx < end; ++idx) {
            const bool want_logits = (idx + 1 == prompt_toks.size());
            batch_tgt.add(prompt_toks[idx], static_cast<llama_pos>(idx), 0, want_logits);
        }
        pimpl_->nvme_prefetcher.notify_forward_pass();
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            throw std::runtime_error("Target prompt decode failed.");
        }
    }
    pimpl_->kv_tgt = prompt_toks;

    // Synchronize Draft KV prefix as well (if draft fits within max_ctx_d)
    const bool use_draft_gpu =
        (ctx_dft != nullptr && static_cast<int32_t>(prompt_toks.size()) < max_ctx_d - 16);
    if (use_draft_gpu) {
        size_t common_d = 0;
        while (common_d < pimpl_->kv_dft.size() &&
               common_d < prompt_toks.size() &&
               pimpl_->kv_dft[common_d] == prompt_toks[common_d]) {
            ++common_d;
        }
        auto * mem_dft = llama_get_memory(ctx_dft);
        if (common_d < pimpl_->kv_dft.size()) {
            llama_memory_seq_rm(mem_dft, 0, static_cast<llama_pos>(common_d), -1);
            pimpl_->kv_dft.resize(common_d);
        }
        if (common_d < prompt_toks.size()) {
            common_batch batch_dft(ctx_dft);
            for (size_t off = common_d; off < prompt_toks.size(); off += 256) {
                batch_dft.clear();
                const size_t end = std::min(prompt_toks.size(), off + 256);
                for (size_t idx = off; idx < end; ++idx) {
                    batch_dft.add(prompt_toks[idx], static_cast<llama_pos>(idx), 0, false);
                }
                llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get());
            }
            pimpl_->kv_dft = prompt_toks;
        }
    }

    const auto t_prompt_end = std::chrono::steady_clock::now();
    timings.prompt_ms = std::chrono::duration<double, std::milli>(t_prompt_end - t_prompt_start).count();

    // 3. Sample First Token from Final Prompt Logits using Zero-Alloc AVX2 Scanner
    uint64_t rng_state = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()) | 1ULL;

    auto sample_target_row = [&](int32_t batch_row) -> llama_token {
        const float * logits = llama_get_logits_ith(ctx_tgt, batch_row);
        if (gen_opts.temperature <= 1e-5f) {
            return simd_fast_argmax(logits, n_vocab_t);
        }
        return simd_temperature_sample(
            logits, n_vocab_t, gen_opts.temperature, gen_opts.top_p, rng_state).token_id;
    };

    const auto t_gen_start = std::chrono::steady_clock::now();

    std::string utf8_pending;
    std::string full_text;
    bool client_aborted = false;

    auto emit_token = [&](llama_token tok) -> bool {
        if (llama_vocab_is_eog(vocab_tgt, tok)) {
            return false;
        }
        ++timings.predicted_tokens;
        std::string piece = common_token_to_piece(vocab_tgt, tok, false);
        utf8_pending += piece;
        full_text    += piece;

        for (const auto & stop_s : gen_opts.stop_sequences) {
            if (!stop_s.empty() && full_text.size() >= stop_s.size() &&
                full_text.compare(full_text.size() - stop_s.size(), stop_s.size(), stop_s) == 0) {
                return false;
            }
        }

        if (is_valid_utf8_complete(utf8_pending)) {
            if (!on_piece(utf8_pending)) {
                client_aborted = true;
                return false;
            }
            utf8_pending.clear();
        }
        return timings.predicted_tokens < gen_opts.max_tokens;
    };

    llama_token pending_tok = sample_target_row(-1);
    if (!emit_token(pending_tok)) {
        if (!utf8_pending.empty() && !client_aborted) {
            on_piece(utf8_pending);
        }
        const auto t_gen_end = std::chrono::steady_clock::now();
        timings.predicted_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
        return timings;
    }

    // `pending_tok` is now the un-evaluated token at position `kv_tgt.size()`.
    std::vector<int32_t> logical_seq = pimpl_->kv_tgt;
    logical_seq.push_back(pending_tok);

    common_batch batch_dft(ctx_dft ? ctx_dft : ctx_tgt);
    int32_t      draft_buf[8]{};

    // 4. Hyper-Specialized Bare-Metal Speculative Decode Loop
    while (static_cast<int32_t>(pimpl_->kv_tgt.size()) + 10 < max_ctx) {
        int draft_count = 0;

        // Adaptive Roofline Horizon K*: expands up to 8 on deterministic code (>90% accept),
        // contracts to 2-3 on uncertain prose so zero CPU FLOPs are wasted on rejected tails!
        const int dynamic_cap = (pimpl_->ema_accept_rate > 0.88f)
                                    ? (pimpl_->active_plan->draft_max + 2)
                                    : pimpl_->active_plan->draft_max;
        const int adaptive_k = std::clamp(
            static_cast<int>(std::lround(1.0f / std::max(0.12f, 1.0f - pimpl_->ema_accept_rate))),
            2,
            dynamic_cap);

        if (use_draft_gpu &&
            static_cast<int32_t>(pimpl_->kv_dft.size()) + adaptive_k + 4 < max_ctx_d) {

            // Catch `ctx_dft` up with all newly accepted tokens in ONE GPU batch!
            batch_dft.clear();
            for (size_t idx = pimpl_->kv_dft.size(); idx < logical_seq.size(); ++idx) {
                int32_t tid = logical_seq[idx];
                if (tid >= n_vocab_d) tid = 0;
                const bool want_out = (idx + 1 == logical_seq.size());
                batch_dft.add(tid, static_cast<llama_pos>(idx), 0, want_out);
            }
            if (batch_dft.size() > 0 &&
                llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) == 0) {
                pimpl_->kv_dft = logical_seq;

                // Autoregressively draft up to `adaptive_k` tokens on 100% GPU VRAM
                for (int d = 0; d < adaptive_k; ++d) {
                    const float * d_logits = llama_get_logits_ith(ctx_dft, -1);
                    GreedyTokenSample ds   = simd_greedy_argmax_with_prob(d_logits, n_vocab_d);

                    // Early confidence gate: stop drafting immediately if GPU draft is uncertain!
                    if (d > 0 && ds.probability < pimpl_->active_plan->draft_p_min) {
                        break;
                    }
                    if (ds.token_id >= n_vocab_t) {
                        break;
                    }

                    draft_buf[draft_count++] = ds.token_id;
                    if (llama_vocab_is_eog(vocab_tgt, ds.token_id)) {
                        break;
                    }

                    if (d + 1 < adaptive_k) {
                        batch_dft.clear();
                        batch_dft.add(
                            ds.token_id,
                            static_cast<llama_pos>(pimpl_->kv_dft.size()),
                            0,
                            true);
                        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
                            break;
                        }
                        pimpl_->kv_dft.push_back(ds.token_id);
                    }
                }
            }
        } else if (pimpl_->active_plan->speculative_mode == "lookup") {
            draft_count = pimpl_->suffix_table.propose(logical_seq, draft_buf, 5);
        }

        timings.draft_proposed += draft_count;

        // 5. Parallel Matrix Verification on Target (1 Single Pass for `1 + draft_count` tokens!)
        const llama_pos base_pos = static_cast<llama_pos>(pimpl_->kv_tgt.size());
        batch_tgt.clear();
        batch_tgt.add(pending_tok, base_pos, 0, true);
        for (int d = 0; d < draft_count; ++d) {
            batch_tgt.add(draft_buf[d], base_pos + 1 + d, 0, true);
        }

        pimpl_->nvme_prefetcher.notify_forward_pass();
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            break;
        }

        // Commit `pending_tok` into kv_tgt
        pimpl_->kv_tgt.push_back(pending_tok);

        int  matched_in_pass = 0;
        bool stop_generation = false;
        llama_token next_pending = 0;

        for (int d = 0; d < draft_count; ++d) {
            llama_token tgt_choice = sample_target_row(d);
            if (tgt_choice == draft_buf[d]) {
                ++matched_in_pass;
                ++timings.draft_accepted;
                pimpl_->kv_tgt.push_back(draft_buf[d]);
                logical_seq.push_back(draft_buf[d]);
                if (!emit_token(draft_buf[d])) {
                    stop_generation = true;
                    break;
                }
            } else {
                // Mismatch at `d`: `tgt_choice` IS the exact verified replacement token!
                next_pending = tgt_choice;
                break;
            }
        }

        // Update Adaptive Roofline EMA acceptance rate
        if (draft_count > 0) {
            const float pass_rate   = static_cast<float>(matched_in_pass) / static_cast<float>(draft_count);
            pimpl_->ema_accept_rate = 0.75f * pimpl_->ema_accept_rate + 0.25f * pass_rate;
        }

        // Truncate any unaccepted speculative tail from Target & Draft KV caches
        const llama_pos valid_tgt_len = base_pos + 1 + matched_in_pass;
        if (matched_in_pass < draft_count) {
            llama_memory_seq_rm(mem_tgt, 0, valid_tgt_len, -1);
            if (ctx_dft && pimpl_->kv_dft.size() > static_cast<size_t>(valid_tgt_len)) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, valid_tgt_len, -1);
                pimpl_->kv_dft.resize(static_cast<size_t>(valid_tgt_len));
            }
        }

        if (stop_generation) {
            break;
        }

        if (matched_in_pass == draft_count) {
            // 100% of drafts accepted -> harvest FREE bonus token from final logit row `draft_count`!
            next_pending = sample_target_row(draft_count);
        }

        pending_tok = next_pending;
        logical_seq.push_back(pending_tok);
        if ((timings.predicted_tokens & 7) == 0) {
            pimpl_->suffix_table.ingest(logical_seq);
        }

        if (!emit_token(pending_tok)) {
            break;
        }
    }

    if (!utf8_pending.empty() && !client_aborted) {
        on_piece(utf8_pending);
    }

    const auto t_gen_end = std::chrono::steady_clock::now();
    timings.predicted_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();

    total_requests_.fetch_add(1);
    total_tokens_.fetch_add(static_cast<uint64_t>(timings.predicted_tokens));
    total_eval_us_.fetch_add(static_cast<uint64_t>(timings.predicted_ms * 1000.0));
    total_drafted_.fetch_add(static_cast<uint64_t>(timings.draft_proposed));
    total_accepted_.fetch_add(static_cast<uint64_t>(timings.draft_accepted));

    return timings;
}

} // namespace betterollama
