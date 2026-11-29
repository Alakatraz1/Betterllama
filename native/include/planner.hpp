#pragma once

#include "gguf_fast_parser.hpp"
#include "hardware_nvml.hpp"
#include "linux_memory.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace betterollama {

struct PlanOptions {
    int         num_ctx          = 4096;
    std::string kv_cache_type    = "auto";  // "auto", "q4_0", "q8_0", "f16"
    std::string speculative_mode = "auto";  // "auto", "draft", "lookup", "off"
    std::string tensor_mode      = "auto";  // "auto", "contiguous", "asymmetric-attn"
    int         draft_max        = 6;
    float       draft_p_min      = 0.76f;
    int         backoff_step     = 0;
};

struct ExecutionPlan {
    std::string              target_tag;
    std::string              target_gguf;
    std::string              draft_tag;
    std::string              draft_gguf;
    std::string              tier_mode;       // "vram-pure", "vram-ram-hybrid", "nvme-elastic-tiered"
    std::string              tier_reason;
    bool                     admissible       = true;
    int                      num_ctx          = 4096;
    int                      batch_size       = 512;
    int                      ubatch_size      = 128;
    std::string              kv_type          = "q4_0";
    bool                     flash_attention  = true;
    int                      n_gpu_layers     = 0;
    int                      total_layers     = 0;
    int                      n_gpu_layers_dft = 0;
    std::string              speculative_mode = "none"; // "draft+lookup", "lookup", "none"
    int                      draft_max        = 6;
    float                    draft_p_min      = 0.76f;
    int                      decode_threads   = 6;
    std::vector<int>         physical_cores;
    std::string              cpu_mask_hex;
    bool                     use_mmap            = true;
    FadvisePolicy            fadvise_policy      = FadvisePolicy::RamResident;
    std::vector<std::string> tensor_overrides;
    int                      moe_cache_mib       = 0;
    float                    moe_cache_cpu_share = 1.0f;
    int                      n_cpu_moe           = 0;
    double                   est_vram_mib        = 0.0;
    double                   est_weights_mib     = 0.0;
    double                   est_moe_cache_mib   = 0.0;
    double                   est_draft_mib       = 0.0;
    double                   est_kv_mib          = 0.0;
    double                   est_compute_mib     = 0.0;
    double                   gpu_weight_pct      = 0.0;
    std::vector<std::string> optimizations;
};

ExecutionPlan build_execution_plan(
    const LocalModelRecord &                target_rec,
    const GGUFModelProfile &                target_prof,
    const SystemSnapshot &                  system,
    const PlanOptions &                     opts = PlanOptions{},
    const std::optional<LocalModelRecord> & draft_rec = std::nullopt,
    const std::optional<GGUFModelProfile> & draft_prof = std::nullopt);

} // namespace betterollama
