#pragma once

#include <cstdint>
#include <string>
#include <utility>

namespace betterollama {

struct PullSummary {
    std::string tag;
    std::string manifest_path;
    std::string model_blob_path;
    uint64_t    total_bytes      = 0;
    uint64_t    downloaded_bytes = 0;
    uint64_t    reused_bytes     = 0;
};

std::string get_writable_store_root();

// Direct multi-threaded HTTPS Range downloader for registry.ollama.ai and hf.co
PullSummary pull_model_native(
    const std::string & identifier,
    bool                with_draft = false,
    bool                quiet      = false,
    int                 num_streams = 6);

std::string copy_model_native(
    const std::string & src_identifier,
    const std::string & dst_identifier);

std::pair<std::string, uint64_t> remove_model_native(
    const std::string & identifier);

std::string recommended_draft_for_family(const std::string & family_name);

} // namespace betterollama
