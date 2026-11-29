#include "registry_downloader.hpp"
#include "gguf_fast_parser.hpp"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <openssl/evp.h>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace betterollama {

namespace {

struct ParsedIdent {
    std::string ns;
    std::string name;
    std::string tag;
};

ParsedIdent parse_ident(const std::string & raw) {
    std::string repo = raw;
    std::string tag  = "latest";
    auto colon = raw.rfind(':');
    if (colon != std::string::npos) {
        repo = raw.substr(0, colon);
        tag  = raw.substr(colon + 1);
    }
    auto slash = repo.find('/');
    if (slash != std::string::npos) {
        return ParsedIdent{repo.substr(0, slash), repo.substr(slash + 1), tag};
    }
    return ParsedIdent{"library", repo, tag};
}

struct UrlParts {
    std::string host;
    int         port = 443;
    std::string path;
    bool        https = true;
};

UrlParts split_url(const std::string & url) {
    UrlParts u;
    std::string rest = url;
    if (rest.rfind("https://", 0) == 0) {
        u.https = true;
        u.port  = 443;
        rest    = rest.substr(8);
    } else if (rest.rfind("http://", 0) == 0) {
        u.https = false;
        u.port  = 80;
        rest    = rest.substr(7);
    }
    auto slash = rest.find('/');
    std::string host_port = (slash == std::string::npos) ? rest : rest.substr(0, slash);
    u.path = (slash == std::string::npos) ? "/" : rest.substr(slash);

    auto colon = host_port.find(':');
    if (colon != std::string::npos) {
        u.host = host_port.substr(0, colon);
        u.port = std::atoi(host_port.substr(colon + 1).c_str());
    } else {
        u.host = host_port;
    }
    return u;
}

std::string format_bytes(double b) {
    const char * units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    int idx = 0;
    while (std::abs(b) >= 1024.0 && idx < 4) {
        b /= 1024.0;
        ++idx;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%6.1f %s", b, units[idx]);
    return std::string(buf);
}

std::string sha256_file_hex(const std::string & path) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("Cannot open file for SHA256 verification: " + path);
    }
    EVP_MD_CTX * ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr);

    std::vector<unsigned char> buf(4ULL * 1024 * 1024);
    while (true) {
        ssize_t r = ::read(fd, buf.data(), buf.size());
        if (r <= 0) break;
        EVP_DigestUpdate(ctx, buf.data(), static_cast<size_t>(r));
    }
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int  hlen = 0;
    EVP_DigestFinal_ex(ctx, hash, &hlen);
    EVP_MD_CTX_free(ctx);
    ::close(fd);

    char hex[65] = {0};
    for (unsigned int i = 0; i < hlen && i < 32; ++i) {
        std::snprintf(hex + i * 2, 3, "%02x", hash[i]);
    }
    return std::string(hex);
}

// Resolve HTTP 302/307 CDN redirects to obtain the direct final download URL & Content-Length.
std::pair<std::string, uint64_t> resolve_redirect_and_size(
    const std::string & initial_url, uint64_t fallback_size) {

    std::string cur_url = initial_url;
    uint64_t    size    = fallback_size;

    for (int hop = 0; hop < 6; ++hop) {
        UrlParts u = split_url(cur_url);
        httplib::SSLClient cli(u.host, u.port);
        cli.set_follow_location(false);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(20, 0);

        httplib::Headers hdrs = {{"User-Agent", "BetterOllama-Native/0.2.0"}, {"Range", "bytes=0-0"}};
        auto res = cli.Get(u.path, hdrs);
        if (!res) {
            break;
        }
        if (res->status == 301 || res->status == 302 || res->status == 303 ||
            res->status == 307 || res->status == 308) {
            std::string loc = res->get_header_value("Location");
            if (loc.empty()) break;
            if (loc[0] == '/') {
                cur_url = (u.https ? "https://" : "http://") + u.host + loc;
            } else {
                cur_url = loc;
            }
            continue;
        }
        if (res->status == 206) {
            std::string cr = res->get_header_value("Content-Range");
            auto slash = cr.rfind('/');
            if (slash != std::string::npos) {
                uint64_t parsed_sz = std::strtoull(cr.c_str() + slash + 1, nullptr, 10);
                if (parsed_sz > 0) size = parsed_sz;
            }
        } else if (res->status == 200 && size == 0) {
            std::string cl = res->get_header_value("Content-Length");
            if (!cl.empty()) {
                size = std::strtoull(cl.c_str(), nullptr, 10);
            }
        }
        break;
    }
    return {cur_url, size};
}

// Multi-connection lock-free `pwrite` parallel Range downloader!
uint64_t parallel_range_download(
    const std::string & initial_url,
    const std::string & dest_blob,
    const std::string & expected_digest,
    uint64_t            expected_size,
    const std::string & label,
    bool                quiet,
    int                 num_streams) {

    auto [final_url, resolved_size] = resolve_redirect_and_size(initial_url, expected_size);
    const uint64_t total_size = resolved_size;
    const std::string part_path = dest_blob + ".part";

    int fd = ::open(part_path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        throw std::runtime_error("Cannot create file: " + part_path);
    }
    if (total_size > 0) {
        if (::ftruncate(fd, static_cast<off_t>(total_size)) != 0) {
            ::close(fd);
            throw std::runtime_error("Failed to preallocate blob file: " + part_path);
        }
    }

    const int streams = (total_size >= 16ULL * 1024 * 1024) ? std::clamp(num_streams, 1, 8) : 1;
    std::atomic<uint64_t> bytes_done{0};
    std::atomic<bool>     failed{false};
    std::string           err_msg;
    std::mutex            err_mtx;

    const auto t_start = std::chrono::steady_clock::now();

    if (total_size > 0 && streams > 1) {
        const uint64_t chunk_len = (total_size + streams - 1) / streams;
        std::vector<std::thread> workers;
        workers.reserve(streams);

        for (int s = 0; s < streams; ++s) {
            const uint64_t start_off = static_cast<uint64_t>(s) * chunk_len;
            if (start_off >= total_size) break;
            const uint64_t end_off = std::min(total_size - 1, start_off + chunk_len - 1);

            workers.emplace_back([&, start_off, end_off]() {
                UrlParts u = split_url(final_url);
                httplib::SSLClient cli(u.host, u.port);
                cli.set_follow_location(true);
                cli.set_connection_timeout(15, 0);
                cli.set_read_timeout(60, 0);

                httplib::Headers hdrs = {
                    {"User-Agent", "BetterOllama-Native/0.2.0"},
                    {"Range", "bytes=" + std::to_string(start_off) + "-" + std::to_string(end_off)},
                };

                uint64_t write_cursor = start_off;
                auto res = cli.Get(
                    u.path,
                    hdrs,
                    [&](const httplib::Response & response) {
                        if (response.status != 206 && response.status != 200) {
                            failed.store(true);
                            return false;
                        }
                        return !failed.load(std::memory_order_relaxed);
                    },
                    [&](const char * data, size_t data_len) {
                        if (failed.load(std::memory_order_relaxed)) return false;
                        size_t rem = data_len;
                        const char * ptr = data;
                        while (rem > 0) {
                            ssize_t w = ::pwrite(fd, ptr, rem, static_cast<off_t>(write_cursor));
                            if (w <= 0) {
                                failed.store(true);
                                return false;
                            }
                            write_cursor += static_cast<size_t>(w);
                            ptr          += w;
                            rem          -= static_cast<size_t>(w);
                            bytes_done.fetch_add(static_cast<uint64_t>(w), std::memory_order_relaxed);
                        }
                        return true;
                    });

                if (!res || (res->status != 206 && res->status != 200)) {
                    failed.store(true);
                    std::lock_guard<std::mutex> lk(err_mtx);
                    err_msg = "Stream range download failed on " + u.host;
                }
            });
        }

        while (true) {
            uint64_t cur = bytes_done.load(std::memory_order_relaxed);
            if (!quiet && total_size > 0) {
                double elapsed = std::max(0.001, std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count());
                double speed = static_cast<double>(cur) / elapsed;
                double pct   = std::min(100.0, static_cast<double>(cur) * 100.0 / static_cast<double>(total_size));
                int    bars  = static_cast<int>(pct / 4.0);
                std::string bar(bars, '#');
                bar.append(25 - bars, '-');
                std::fprintf(stdout, "\r  %-22s [%s] %5.1f%%  %s/%s  %s/s (%dx TLS)   ",
                             label.c_str(), bar.c_str(), pct,
                             format_bytes(static_cast<double>(cur)).c_str(),
                             format_bytes(static_cast<double>(total_size)).c_str(),
                             format_bytes(speed).c_str(), streams);
                std::fflush(stdout);
            }
            if (cur >= total_size || failed.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        for (auto & th : workers) {
            if (th.joinable()) th.join();
        }
        if (!quiet) {
            std::fprintf(stdout, "\n");
            std::fflush(stdout);
        }
    } else {
        // Single-stream fallback for small manifests/configs or unknown Content-Length
        UrlParts u = split_url(final_url);
        httplib::SSLClient cli(u.host, u.port);
        cli.set_follow_location(true);
        cli.set_connection_timeout(15, 0);
        cli.set_read_timeout(60, 0);

        uint64_t write_cursor = 0;
        auto res = cli.Get(
            u.path,
            httplib::Headers{{"User-Agent", "BetterOllama-Native/0.2.0"}},
            [&](const char * data, size_t data_len) {
                ssize_t w = ::pwrite(fd, data, data_len, static_cast<off_t>(write_cursor));
                if (w < 0) {
                    failed.store(true);
                    return false;
                }
                write_cursor += static_cast<size_t>(w);
                bytes_done.fetch_add(static_cast<uint64_t>(w), std::memory_order_relaxed);
                return true;
            });
        if (!res || res->status >= 400) {
            failed.store(true);
            err_msg = "HTTP download failed for " + label;
        }
    }

    ::close(fd);
    if (failed.load()) {
        ::unlink(part_path.c_str());
        throw std::runtime_error(err_msg.empty() ? "Download failed" : err_msg);
    }

    if (!expected_digest.empty() && expected_digest.rfind("sha256:", 0) == 0) {
        std::string want = expected_digest.substr(7);
        if (!quiet) {
            std::fprintf(stdout, "  Verifying sha256 (%s)... ", want.substr(0, 12).c_str());
            std::fflush(stdout);
        }
        std::string got = sha256_file_hex(part_path);
        if (got != want) {
            ::unlink(part_path.c_str());
            throw std::runtime_error("SHA256 mismatch: expected " + want + ", got " + got);
        }
        if (!quiet) {
            std::fprintf(stdout, "OK\n");
        }
    }

    std::error_code ec;
    fs::rename(part_path, dest_blob, ec);
    if (ec) {
        throw std::runtime_error("Failed to finalize blob: " + ec.message());
    }
    return bytes_done.load();
}

std::string find_existing_blob(const std::string & digest) {
    std::string safe = digest;
    std::replace(safe.begin(), safe.end(), ':', '-');
    for (const auto & root : discover_ollama_roots()) {
        fs::path cand = fs::path(root) / "blobs" / safe;
        struct stat st {};
        if (::stat(cand.c_str(), &st) == 0 && st.st_size > 0) {
            return cand.string();
        }
    }
    return {};
}

PullSummary pull_hf_gguf(const std::string & identifier, bool quiet, int num_streams) {
    std::string stripped = identifier;
    for (const char * pfx : {"https://huggingface.co/", "huggingface.co/", "hf.co/"}) {
        size_t plen = std::strlen(pfx);
        if (stripped.rfind(pfx, 0) == 0) {
            stripped = stripped.substr(plen);
            break;
        }
    }

    std::string repo_id  = stripped;
    std::string selector = "Q4_K_M";
    auto colon = stripped.find(':');
    if (colon != std::string::npos) {
        repo_id  = stripped.substr(0, colon);
        selector = stripped.substr(colon + 1);
    }

    httplib::SSLClient api_cli("huggingface.co", 443);
    api_cli.set_follow_location(true);
    auto res = api_cli.Get("/api/models/" + repo_id, httplib::Headers{{"User-Agent", "BetterOllama-Native/0.2.0"}});
    if (!res || res->status != 200) {
        throw std::runtime_error("HuggingFace repository not found: " + repo_id);
    }

    json info = json::parse(res->body);
    std::string chosen;
    std::string sel_low = selector;
    std::transform(sel_low.begin(), sel_low.end(), sel_low.begin(), ::tolower);

    for (const auto & sib : info.value("siblings", json::array())) {
        std::string rfn = sib.value("rfilename", "");
        std::string low = rfn;
        std::transform(low.begin(), low.end(), low.begin(), ::tolower);
        if (low.size() > 5 && low.substr(low.size() - 5) == ".gguf") {
            if (chosen.empty()) chosen = rfn;
            if (low == sel_low || low.find(sel_low) != std::string::npos) {
                chosen = rfn;
                break;
            }
        }
    }
    if (chosen.empty()) {
        throw std::runtime_error("No .gguf files found in HuggingFace repo: " + repo_id);
    }

    std::string store = get_writable_store_root();
    std::string tmp_blob = store + "/blobs/hf-tmp-" + fs::path(chosen).filename().string();
    std::string dl_url   = "https://huggingface.co/" + repo_id + "/resolve/main/" + chosen;

    if (!quiet) {
        std::cout << "[BetterOllama] Pulling '" << chosen << "' from HuggingFace (" << repo_id << ")...\n";
    }
    uint64_t dl_b = parallel_range_download(
        dl_url, tmp_blob, "", 0, chosen.substr(0, 22), quiet, num_streams);

    std::string hex = sha256_file_hex(tmp_blob);
    std::string dg  = "sha256:" + hex;
    struct stat st {};
    ::stat(tmp_blob.c_str(), &st);
    uint64_t sz = static_cast<uint64_t>(st.st_size);

    std::string final_blob = store + "/blobs/sha256-" + hex;
    fs::rename(tmp_blob, final_blob);

    auto slash = repo_id.find('/');
    std::string org  = repo_id.substr(0, slash);
    std::string repo = repo_id.substr(slash + 1);
    std::transform(org.begin(), org.end(), org.begin(), ::tolower);
    std::transform(repo.begin(), repo.end(), repo.begin(), ::tolower);

    json manifest = {
        {"schemaVersion", 2},
        {"mediaType", "application/vnd.docker.distribution.manifest.v2+json"},
        {"config", {{"mediaType", "application/vnd.docker.container.image.v1+json"}, {"digest", dg}, {"size", sz}}},
        {"layers", json::array({{{"mediaType", "application/vnd.ollama.image.model"}, {"digest", dg}, {"size", sz}}})},
    };

    fs::path mpath = fs::path(store) / "manifests" / "hf.co" / org / repo / sel_low;
    fs::create_directories(mpath.parent_path());
    {
        std::ofstream mfh(mpath);
        mfh << manifest.dump(2);
    }

    std::string final_tag = org + "/" + repo + ":" + sel_low;
    if (!quiet) {
        std::cout << "[BetterOllama] Successfully installed '" << final_tag << "'!\n";
    }
    return PullSummary{final_tag, mpath.string(), final_blob, sz, dl_b, 0};
}

} // namespace

std::string recommended_draft_for_family(const std::string & family_name) {
    std::string f = family_name;
    std::transform(f.begin(), f.end(), f.begin(), ::tolower);
    if (f == "qwen2.5-coder") return "qwen2.5-coder:0.5b";
    if (f == "qwen2.5")       return "qwen2.5:0.5b";
    if (f == "qwen3")         return "qwen3:0.6b";
    if (f == "llama3.2" || f == "llama3.1") return "llama3.2:1b";
    if (f == "deepseek-r1")   return "deepseek-r1:1.5b";
    if (f == "gemma2")        return "gemma2:2b";
    return {};
}

std::string get_writable_store_root() {
    for (const char * k : {"BETTEROLLAMA_MODELS", "OLLAMA_MODELS"}) {
        const char * v = std::getenv(k);
        if (v && *v) {
            fs::create_directories(fs::path(v) / "blobs");
            fs::create_directories(fs::path(v) / "manifests");
            return v;
        }
    }
    if (::geteuid() != 0) {
        const char * home = std::getenv("HOME");
        std::string ustore = std::string(home ? home : ".") + "/.ollama/models";
        fs::create_directories(fs::path(ustore) / "blobs");
        fs::create_directories(fs::path(ustore) / "manifests");
        return ustore;
    }
    for (const auto & r : discover_ollama_roots()) {
        if (::access(r.c_str(), W_OK) == 0) {
            fs::create_directories(fs::path(r) / "blobs");
            fs::create_directories(fs::path(r) / "manifests");
            return r;
        }
    }
    const char * home = std::getenv("HOME");
    std::string fb = std::string(home ? home : ".") + "/.ollama/models";
    fs::create_directories(fs::path(fb) / "blobs");
    fs::create_directories(fs::path(fb) / "manifests");
    return fb;
}

PullSummary pull_model_native(
    const std::string & identifier, bool with_draft, bool quiet, int num_streams) {

    if (identifier.rfind("hf.co/", 0) == 0 ||
        identifier.rfind("huggingface.co/", 0) == 0 ||
        identifier.rfind("https://huggingface.co/", 0) == 0) {
        return pull_hf_gguf(identifier, quiet, num_streams);
    }

    ParsedIdent pi = parse_ident(identifier);
    std::string canonical = (pi.ns == "library")
                                ? (pi.name + ":" + pi.tag)
                                : (pi.ns + "/" + pi.name + ":" + pi.tag);

    if (!quiet) {
        std::cout << "[BetterOllama] Fetching manifest for '" << canonical << "'...\n";
    }

    httplib::SSLClient cli("registry.ollama.ai", 443);
    cli.set_follow_location(true);
    cli.set_connection_timeout(15, 0);
    httplib::Headers hdrs = {
        {"Accept", "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"},
        {"User-Agent", "BetterOllama-Native/0.2.0"},
    };
    auto mres = cli.Get("/v2/" + pi.ns + "/" + pi.name + "/manifests/" + pi.tag, hdrs);
    if (!mres || mres->status != 200) {
        throw std::runtime_error(
            "Model '" + canonical + "' not found on registry.ollama.ai (HTTP " +
            (mres ? std::to_string(mres->status) : "timeout") + ")");
    }

    json manifest = json::parse(mres->body);
    std::string store = get_writable_store_root();

    std::vector<json> items;
    if (manifest.contains("config") && manifest["config"].is_object()) {
        items.push_back(manifest["config"]);
    }
    for (const auto & l : manifest.value("layers", json::array())) {
        items.push_back(l);
    }

    PullSummary summary;
    summary.tag = canonical;

    for (const auto & item : items) {
        std::string dg = item.value("digest", "");
        uint64_t    sz = item.value("size", uint64_t{0});
        std::string mt = item.value("mediaType", "");
        if (dg.empty()) continue;

        summary.total_bytes += sz;
        std::string safe = dg;
        std::replace(safe.begin(), safe.end(), ':', '-');
        std::string dest_blob = store + "/blobs/" + safe;
        if (mt == "application/vnd.ollama.image.model") {
            summary.model_blob_path = dest_blob;
        }

        std::string existing = find_existing_blob(dg);
        if (!existing.empty()) {
            summary.reused_bytes += sz;
            std::error_code ec;
            if (!fs::equivalent(existing, dest_blob, ec)) {
                fs::create_hard_link(existing, dest_blob, ec);
                if (ec) {
                    ec.clear();
                    fs::create_symlink(existing, dest_blob, ec);
                }
            }
            if (!quiet) {
                std::cout << "  Layer " << dg.substr(7, 12) << " already present ("
                          << format_bytes(static_cast<double>(sz)) << ") — zero-copy linked.\n";
            }
            continue;
        }

        std::string blob_url = "https://registry.ollama.ai/v2/" + pi.ns + "/" + pi.name + "/blobs/" + dg;
        summary.downloaded_bytes += parallel_range_download(
            blob_url, dest_blob, dg, sz, "pulling " + dg.substr(7, 12), quiet, num_streams);
    }

    fs::path mpath = fs::path(store) / "manifests" / "registry.ollama.ai" / pi.ns / pi.name / pi.tag;
    fs::create_directories(mpath.parent_path());
    {
        std::ofstream mfh(mpath);
        mfh << mres->body;
    }
    summary.manifest_path = mpath.string();

    if (!quiet) {
        std::cout << "[BetterOllama] Successfully pulled '" << canonical << "'!\n";
    }

    if (with_draft) {
        std::string dcand = recommended_draft_for_family(pi.name);
        if (!dcand.empty() && dcand != canonical) {
            if (!quiet) {
                std::cout << "[BetterOllama] Auto-pulling matched GPU draft companion '" << dcand << "'...\n";
            }
            try {
                pull_model_native(dcand, false, quiet, num_streams);
            } catch (...) {
            }
        }
    }
    return summary;
}

std::string copy_model_native(const std::string & src_ident, const std::string & dst_ident) {
    ParsedIdent s = parse_ident(src_ident);
    ParsedIdent d = parse_ident(dst_ident);

    fs::path src_mpath;
    fs::path src_root;
    for (const auto & r : discover_ollama_roots()) {
        for (const char * dom : {"registry.ollama.ai", "hf.co"}) {
            fs::path cand = fs::path(r) / "manifests" / dom / s.ns / s.name / s.tag;
            if (fs::is_regular_file(cand)) {
                src_mpath = cand;
                src_root  = r;
                break;
            }
        }
        if (!src_mpath.empty()) break;
    }
    if (src_mpath.empty()) {
        throw std::runtime_error("Source model '" + src_ident + "' not found.");
    }

    std::ifstream fh(src_mpath);
    std::string raw((std::istreambuf_iterator<char>(fh)), std::istreambuf_iterator<char>());
    json manifest = json::parse(raw);

    std::string dst_root = get_writable_store_root();
    std::error_code ec;
    if (!fs::equivalent(src_root, dst_root, ec)) {
        std::vector<json> items;
        if (manifest.contains("config")) items.push_back(manifest["config"]);
        for (const auto & l : manifest.value("layers", json::array())) items.push_back(l);
        for (const auto & it : items) {
            std::string dg = it.value("digest", "");
            if (dg.empty()) continue;
            std::string safe = dg;
            std::replace(safe.begin(), safe.end(), ':', '-');
            fs::path sb = src_root / "blobs" / safe;
            fs::path db = fs::path(dst_root) / "blobs" / safe;
            if (fs::exists(sb) && !fs::exists(db)) {
                fs::create_hard_link(sb, db, ec);
                if (ec) {
                    ec.clear();
                    fs::create_symlink(sb, db, ec);
                }
            }
        }
    }

    fs::path dst_mpath = fs::path(dst_root) / "manifests" / "registry.ollama.ai" / d.ns / d.name / d.tag;
    fs::create_directories(dst_mpath.parent_path());
    {
        std::ofstream out(dst_mpath);
        out << raw;
    }
    return (d.ns == "library") ? (d.name + ":" + d.tag) : (d.ns + "/" + d.name + ":" + d.tag);
}

std::pair<std::string, uint64_t> remove_model_native(const std::string & identifier) {
    ParsedIdent p = parse_ident(identifier);
    std::string canonical = (p.ns == "library")
                                ? (p.name + ":" + p.tag)
                                : (p.ns + "/" + p.name + ":" + p.tag);

    std::vector<std::pair<fs::path, fs::path>> hits;
    for (const auto & r : discover_ollama_roots()) {
        for (const char * dom : {"registry.ollama.ai", "hf.co"}) {
            fs::path cand = fs::path(r) / "manifests" / dom / p.ns / p.name / p.tag;
            if (fs::is_regular_file(cand)) {
                hits.emplace_back(r, cand);
            }
        }
    }
    if (hits.empty()) {
        throw std::runtime_error("Model '" + identifier + "' is not installed.");
    }

    uint64_t freed = 0;
    for (const auto & [root, mpath] : hits) {
        if (::access(mpath.parent_path().c_str(), W_OK) != 0) {
            throw std::runtime_error(
                "Model '" + canonical + "' lives in system root '" + root.string() +
                "'. Run `sudo ./betterollama rm " + canonical + "`.");
        }

        std::set<std::string> target_digests;
        {
            std::ifstream fh(mpath);
            json m = json::parse(fh);
            if (m.contains("config") && m["config"].contains("digest")) {
                target_digests.insert(m["config"].value("digest", ""));
            }
            for (const auto & l : m.value("layers", json::array())) {
                target_digests.insert(l.value("digest", ""));
            }
        }

        std::error_code ec;
        fs::remove(mpath, ec);

        // Collect all remaining referenced digests in `root`
        std::set<std::string> still_used;
        fs::path mroot = root / "manifests";
        for (const auto & entry : fs::recursive_directory_iterator(mroot, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            try {
                std::ifstream rfh(entry.path());
                json rm = json::parse(rfh);
                if (rm.contains("config")) still_used.insert(rm["config"].value("digest", ""));
                for (const auto & l : rm.value("layers", json::array())) {
                    still_used.insert(l.value("digest", ""));
                }
            } catch (...) {
            }
        }

        for (const auto & dg : target_digests) {
            if (dg.empty() || still_used.count(dg)) continue;
            std::string safe = dg;
            std::replace(safe.begin(), safe.end(), ':', '-');
            fs::path bpath = root / "blobs" / safe;
            struct stat st {};
            if (::lstat(bpath.c_str(), &st) == 0) {
                if (S_ISREG(st.st_mode) && st.st_nlink == 1) {
                    freed += static_cast<uint64_t>(st.st_size);
                }
                ::unlink(bpath.c_str());
            }
        }
    }
    return {canonical, freed};
}

} // namespace betterollama
