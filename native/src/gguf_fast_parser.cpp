#include "gguf_fast_parser.hpp"

#include "ggml.h"
#include "gguf.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <sys/stat.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace betterollama {

bool GGUFModelProfile::is_moe() const noexcept {
    if (expert_count > 1) {
        return true;
    }
    for (const auto & l : layers) {
        if (l.ffn_moe_bytes > 0) {
            return true;
        }
    }
    return false;
}

double GGUFModelProfile::bits_per_weight() const noexcept {
    if (total_parameters == 0) {
        return 0.0;
    }
    return (static_cast<double>(total_tensor_bytes) * 8.0) / static_cast<double>(total_parameters);
}

uint64_t GGUFModelProfile::kv_cache_bytes_per_layer(int num_ctx, double bytes_per_elem) const noexcept {
    const double k_elems = static_cast<double>(num_ctx) * head_count_kv * head_dim_k;
    const double v_elems = static_cast<double>(num_ctx) * head_count_kv * head_dim_v;
    return static_cast<uint64_t>((k_elems + v_elems) * bytes_per_elem);
}

namespace {

int get_gguf_int(const gguf_context * ctx, const std::string & key, int fallback) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return static_cast<int>(gguf_get_val_u8(ctx, id));
        case GGUF_TYPE_INT8:   return static_cast<int>(gguf_get_val_i8(ctx, id));
        case GGUF_TYPE_UINT16: return static_cast<int>(gguf_get_val_u16(ctx, id));
        case GGUF_TYPE_INT16:  return static_cast<int>(gguf_get_val_i16(ctx, id));
        case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(ctx, id));
        case GGUF_TYPE_INT32:  return static_cast<int>(gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(ctx, id));
        case GGUF_TYPE_INT64:  return static_cast<int>(gguf_get_val_i64(ctx, id));
        default:               return fallback;
    }
}

std::string get_gguf_str(const gguf_context * ctx, const std::string & key, const std::string & fallback) {
    int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return fallback;
    }
    const char * s = gguf_get_val_str(ctx, id);
    return s ? std::string(s) : fallback;
}

std::string read_small_file(const fs::path & p, size_t max_bytes = 65536) {
    std::ifstream fh(p, std::ios::binary);
    if (!fh.is_open()) {
        return {};
    }
    std::string out(max_bytes, '\0');
    fh.read(out.data(), static_cast<std::streamsize>(max_bytes));
    out.resize(static_cast<size_t>(fh.gcount()));
    return out;
}

} // namespace

GGUFModelProfile inspect_gguf_fast(const std::string & path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        throw std::runtime_error("GGUF file does not exist: " + path);
    }

    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = nullptr;

    gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) {
        throw std::runtime_error("Failed to parse GGUF binary header: " + path);
    }

    GGUFModelProfile prof;
    prof.path            = path;
    prof.file_size_bytes = static_cast<uint64_t>(st.st_size);
    prof.version         = gguf_get_version(gctx);
    prof.architecture    = get_gguf_str(gctx, "general.architecture", "llama");
    prof.name            = get_gguf_str(gctx, "general.name", fs::path(path).filename().string());

    const std::string & a = prof.architecture;
    prof.block_count       = get_gguf_int(gctx, a + ".block_count", 0);
    prof.context_length    = get_gguf_int(gctx, a + ".context_length", 4096);
    prof.embedding_length  = get_gguf_int(gctx, a + ".embedding_length", 4096);
    prof.feed_forward_len  = get_gguf_int(gctx, a + ".feed_forward_length", prof.embedding_length * 4);
    prof.head_count        = get_gguf_int(gctx, a + ".attention.head_count", 32);
    prof.head_count_kv     = get_gguf_int(gctx, a + ".attention.head_count_kv", prof.head_count);
    const int def_hdim     = prof.embedding_length / std::max(1, prof.head_count);
    prof.head_dim_k        = get_gguf_int(gctx, a + ".attention.key_length", def_hdim);
    prof.head_dim_v        = get_gguf_int(gctx, a + ".attention.value_length", def_hdim);
    prof.expert_count      = get_gguf_int(gctx, a + ".expert_count", 0);
    prof.expert_used_count = get_gguf_int(gctx, a + ".expert_used_count", 0);

    int64_t tok_id = gguf_find_key(gctx, "tokenizer.ggml.tokens");
    if (tok_id >= 0 && gguf_get_kv_type(gctx, tok_id) == GGUF_TYPE_ARRAY) {
        prof.vocab_size = static_cast<int>(gguf_get_arr_n(gctx, tok_id));
    } else {
        prof.vocab_size = get_gguf_int(gctx, a + ".vocab_size", 32000);
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    std::map<int, LayerFootprint> layer_map;
    std::map<std::string, uint64_t> quant_hist;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname_c = gguf_get_tensor_name(gctx, i);
        if (!tname_c) continue;
        std::string tname(tname_c);
        enum ggml_type ttype = gguf_get_tensor_type(gctx, i);
        const size_t tbytes  = gguf_get_tensor_size(gctx, i);

        const size_t blck = ggml_blck_size(ttype);
        const size_t tsz  = ggml_type_size(ttype);
        const uint64_t nelems = (tsz > 0) ? (static_cast<uint64_t>(tbytes) / tsz) * blck : 0;

        prof.total_parameters   += nelems;
        prof.total_tensor_bytes += tbytes;

        if (tname.rfind("blk.", 0) == 0) {
            size_t dot2 = tname.find('.', 4);
            if (dot2 != std::string::npos) {
                int lidx = std::atoi(tname.substr(4, dot2 - 4).c_str());
                std::string suffix = tname.substr(dot2 + 1);
                auto & lf = layer_map[lidx];
                lf.index  = lidx;

                if (suffix.rfind("attn_", 0) == 0) {
                    lf.attn_bytes += tbytes;
                } else if (suffix.find("_exps") != std::string::npos) {
                    lf.ffn_moe_bytes += tbytes;
                } else if (suffix.find("ffn_gate_inp") != std::string::npos) {
                    lf.attn_bytes += tbytes;
                } else if (suffix.rfind("ffn_", 0) == 0 && suffix.find("norm") == std::string::npos) {
                    lf.ffn_dense_bytes += tbytes;
                } else {
                    lf.norm_other_bytes += tbytes;
                }

                if (ttype != GGML_TYPE_F32 && ttype != GGML_TYPE_F16 && ttype != GGML_TYPE_BF16) {
                    const char * qname = ggml_type_name(ttype);
                    if (qname) {
                        quant_hist[qname] += tbytes;
                    }
                }
            }
        } else if (tname.rfind("token_embd", 0) == 0) {
            prof.token_embd_bytes += tbytes;
        } else if (tname.rfind("output.", 0) == 0 || tname == "output") {
            prof.output_head_bytes += tbytes;
        }
    }

    if (prof.block_count <= 0) {
        prof.block_count = static_cast<int>(layer_map.size());
    }
    prof.layers.resize(prof.block_count);
    for (int i = 0; i < prof.block_count; ++i) {
        auto it = layer_map.find(i);
        if (it != layer_map.end()) {
            prof.layers[i] = it->second;
        } else {
            prof.layers[i].index = i;
        }
    }

    if (!quant_hist.empty()) {
        auto best = std::max_element(
            quant_hist.begin(), quant_hist.end(),
            [](const auto & a, const auto & b) { return a.second < b.second; });
        std::string q = best->first;
        std::transform(q.begin(), q.end(), q.begin(), ::toupper);
        prof.dominant_quant = q;
    }

    gguf_free(gctx);
    return prof;
}

std::vector<std::string> discover_ollama_roots() {
    std::vector<std::string> candidates;
    for (const char * env_key : {"BETTEROLLAMA_MODELS", "OLLAMA_MODELS"}) {
        const char * val = std::getenv(env_key);
        if (val && *val) {
            candidates.emplace_back(val);
        }
    }
    const char * home = std::getenv("HOME");
    if (home && *home) {
        candidates.push_back(std::string(home) + "/.ollama/models");
    }
    candidates.emplace_back("/usr/share/ollama/.ollama/models");
    candidates.emplace_back("/var/lib/ollama/.ollama/models");

    std::vector<std::string> roots;
    std::set<std::string> seen;
    for (const auto & c : candidates) {
        std::error_code ec;
        if (fs::is_directory(c, ec)) {
            std::string canon = fs::weakly_canonical(c, ec).string();
            if (seen.insert(canon).second) {
                roots.push_back(c);
            }
        }
    }
    return roots;
}

std::vector<LocalModelRecord> list_local_models() {
    std::map<std::string, LocalModelRecord> records;

    for (const auto & root_str : discover_ollama_roots()) {
        fs::path root(root_str);
        fs::path manifests_dir = root / "manifests";
        std::error_code ec;
        if (!fs::is_directory(manifests_dir, ec)) {
            continue;
        }

        for (const auto & entry : fs::recursive_directory_iterator(manifests_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string fname = entry.path().filename().string();
            if (fname.empty() || fname[0] == '.') continue;

            fs::path rel = fs::relative(entry.path(), manifests_dir, ec);
            std::vector<std::string> parts;
            for (const auto & p : rel) {
                parts.push_back(p.string());
            }

            std::string family, variant, tag;
            if (parts.size() >= 4 && parts[0] == "registry.ollama.ai" && parts[1] == "library") {
                family  = parts[2];
                variant = parts[3];
                tag     = family + ":" + variant;
            } else if (parts.size() >= 4 && (parts[0] == "registry.ollama.ai" || parts[0] == "hf.co")) {
                family  = parts[1] + "/" + parts[2];
                variant = parts[3];
                tag     = family + ":" + variant;
            } else if (parts.size() >= 2) {
                family  = parts[parts.size() - 2];
                variant = parts.back();
                tag     = family + ":" + variant;
            } else {
                continue;
            }

            if (records.count(tag)) {
                continue;
            }

            try {
                std::ifstream mfh(entry.path());
                json manifest = json::parse(mfh);
                std::string model_dg, sys_prompt, tmpl;
                uint64_t model_sz = 0;

                if (manifest.contains("layers") && manifest["layers"].is_array()) {
                    for (const auto & layer : manifest["layers"]) {
                        std::string mt = layer.value("mediaType", "");
                        std::string dg = layer.value("digest", "");
                        std::string safe = dg;
                        std::replace(safe.begin(), safe.end(), ':', '-');
                        fs::path bpath = root / "blobs" / safe;

                        if (mt == "application/vnd.ollama.image.model") {
                            model_dg = dg;
                            model_sz = layer.value("size", uint64_t{0});
                        } else if (mt == "application/vnd.ollama.image.system") {
                            sys_prompt = read_small_file(bpath);
                        } else if (mt == "application/vnd.ollama.image.template") {
                            tmpl = read_small_file(bpath);
                        }
                    }
                }

                if (model_dg.empty()) continue;
                std::string safe = model_dg;
                std::replace(safe.begin(), safe.end(), ':', '-');
                fs::path blob_path = root / "blobs" / safe;
                struct stat bst {};
                if (::stat(blob_path.c_str(), &bst) != 0) continue;
                if (model_sz == 0) model_sz = static_cast<uint64_t>(bst.st_size);

                LocalModelRecord rec;
                rec.tag           = tag;
                rec.family        = family;
                rec.variant       = variant;
                rec.gguf_path     = blob_path.string();
                rec.size_bytes    = model_sz;
                rec.mtime_epoch   = bst.st_mtime;
                rec.digest        = model_dg;
                rec.system_prompt = sys_prompt;
                rec.chat_template = tmpl;
                records.emplace(tag, std::move(rec));
            } catch (...) {
                continue;
            }
        }
    }

    // Also scan local ./models/*.gguf if present
    std::error_code ec;
    fs::path local_dir = fs::current_path(ec) / "models";
    if (fs::is_directory(local_dir, ec)) {
        for (const auto & entry : fs::recursive_directory_iterator(local_dir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() == ".gguf") {
                struct stat st {};
                if (::stat(entry.path().c_str(), &st) != 0) continue;
                std::string stem = entry.path().stem().string();
                if (!records.count(stem)) {
                    LocalModelRecord rec;
                    rec.tag         = stem;
                    rec.family      = stem;
                    rec.variant     = "gguf";
                    rec.gguf_path   = fs::absolute(entry.path()).string();
                    rec.size_bytes  = static_cast<uint64_t>(st.st_size);
                    rec.mtime_epoch = st.st_mtime;
                    rec.digest      = "file:" + stem;
                    records.emplace(stem, std::move(rec));
                }
            }
        }
    }

    std::vector<LocalModelRecord> out;
    out.reserve(records.size());
    for (auto & kv : records) {
        out.push_back(std::move(kv.second));
    }
    return out;
}

LocalModelRecord resolve_local_model(const std::string & identifier) {
    struct stat st {};
    if (::stat(identifier.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        fs::path p = fs::absolute(identifier);
        LocalModelRecord rec;
        rec.tag         = p.stem().string();
        rec.family      = rec.tag;
        rec.variant     = "file";
        rec.gguf_path   = p.string();
        rec.size_bytes  = static_cast<uint64_t>(st.st_size);
        rec.mtime_epoch = st.st_mtime;
        rec.digest      = "file:" + p.filename().string();
        return rec;
    }

    auto models = list_local_models();
    std::string normalized = (identifier.find(':') != std::string::npos)
                                 ? identifier
                                 : (identifier + ":latest");

    for (const auto & r : models) {
        if (r.tag == identifier || r.tag == normalized) {
            return r;
        }
    }

    std::vector<LocalModelRecord> prefix_matches;
    for (const auto & r : models) {
        if (r.tag.rfind(identifier, 0) == 0) {
            prefix_matches.push_back(r);
        }
    }
    if (!prefix_matches.empty()) {
        std::sort(prefix_matches.begin(), prefix_matches.end(),
                  [](const LocalModelRecord & a, const LocalModelRecord & b) {
                      return a.size_bytes > b.size_bytes;
                  });
        return prefix_matches.front();
    }

    throw std::runtime_error("Model '" + identifier + "' not found locally.");
}

std::optional<LocalModelRecord> find_compatible_draft_model(
    const LocalModelRecord & target,
    const GGUFModelProfile & target_prof,
    uint64_t                 max_draft_bytes) {

    auto candidates = list_local_models();
    std::optional<LocalModelRecord> best;
    int best_score = -1;

    std::string base_fam = target.family;
    auto slash = base_fam.rfind('/');
    if (slash != std::string::npos) {
        base_fam = base_fam.substr(slash + 1);
    }
    std::transform(base_fam.begin(), base_fam.end(), base_fam.begin(), ::tolower);
    std::string fam_root = base_fam.substr(0, base_fam.find('-'));

    for (const auto & cand : candidates) {
        if (cand.gguf_path == target.gguf_path) continue;
        if (cand.size_bytes > max_draft_bytes) continue;
        if (cand.size_bytes * 3 >= target.size_bytes) continue;

        try {
            auto cprof = inspect_gguf_fast(cand.gguf_path);
            if (cprof.architecture != target_prof.architecture) continue;
            if (target_prof.vocab_size > 0 && cprof.vocab_size > 0 &&
                std::abs(cprof.vocab_size - target_prof.vocab_size) > 512) {
                continue;
            }

            int score = 10;
            std::string cfam = cand.family;
            auto cs = cfam.rfind('/');
            if (cs != std::string::npos) cfam = cfam.substr(cs + 1);
            std::transform(cfam.begin(), cfam.end(), cfam.begin(), ::tolower);

            if (cfam == base_fam) {
                score += 50;
            } else if (!fam_root.empty() && cfam.rfind(fam_root, 0) == 0) {
                score += 25;
            }
            if (cand.size_bytes <= 550ULL * 1024 * 1024) {
                score += 15;
            }
            if (score > best_score) {
                best_score = score;
                best       = cand;
            }
        } catch (...) {
            continue;
        }
    }
    return best;
}

} // namespace betterollama
