#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace betterollama {

struct LayerFootprint {
    int      index            = 0;
    uint64_t attn_bytes       = 0;
    uint64_t ffn_dense_bytes  = 0;
    uint64_t ffn_moe_bytes    = 0;
    uint64_t norm_other_bytes = 0;

    uint64_t total_bytes() const noexcept {
        return attn_bytes + ffn_dense_bytes + ffn_moe_bytes + norm_other_bytes;
    }
};

struct GGUFModelProfile {
    std::string                 path;
    uint64_t                    file_size_bytes    = 0;
    uint32_t                    version            = 3;
    std::string                 architecture       = "llama";
    std::string                 name;
    int                         block_count        = 0;
    int                         context_length     = 4096;
    int                         embedding_length   = 4096;
    int                         feed_forward_len   = 11008;
    int                         head_count         = 32;
    int                         head_count_kv      = 32;
    int                         head_dim_k         = 128;
    int                         head_dim_v         = 128;
    int                         vocab_size         = 32000;
    int                         expert_count       = 0;
    int                         expert_used_count  = 0;
    std::string                 dominant_quant     = "F16";
    uint64_t                    total_parameters   = 0;
    uint64_t                    total_tensor_bytes = 0;
    uint64_t                    token_embd_bytes   = 0;
    uint64_t                    output_head_bytes  = 0;
    std::vector<LayerFootprint> layers;

    bool is_moe() const noexcept;
    double bits_per_weight() const noexcept;
    uint64_t kv_cache_bytes_per_layer(int num_ctx, double bytes_per_elem) const noexcept;
};

struct LocalModelRecord {
    std::string tag;
    std::string family;
    std::string variant;
    std::string gguf_path;
    uint64_t    size_bytes    = 0;
    int64_t     mtime_epoch   = 0;
    std::string digest;
    std::string system_prompt;
    std::string chat_template;

    double size_gib() const noexcept {
        return static_cast<double>(size_bytes) / (1024.0 * 1024.0 * 1024.0);
    }
};

// Sub-millisecond zero-weight-read GGUF header & tensor directory inspector using gguf_init_from_file(no_alloc=true).
GGUFModelProfile inspect_gguf_fast(const std::string & path);

std::vector<std::string>      discover_ollama_roots();
std::vector<LocalModelRecord> list_local_models();
LocalModelRecord              resolve_local_model(const std::string & identifier);

std::optional<LocalModelRecord> find_compatible_draft_model(
    const LocalModelRecord & target,
    const GGUFModelProfile & target_prof,
    uint64_t                 max_draft_bytes = 900ULL * 1024 * 1024);

} // namespace betterollama
