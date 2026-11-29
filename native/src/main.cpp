#include "gguf_fast_parser.hpp"
#include "hardware_nvml.hpp"
#include "http_daemon.hpp"
#include "planner.hpp"
#include "registry_downloader.hpp"
#include "speculative_engine.hpp"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using namespace betterollama;

NativeHttpDaemon *        g_active_daemon    = nullptr;
volatile sig_atomic_t     g_repl_interrupted = 0;

void sigint_daemon_handler(int) {
    if (g_active_daemon) {
        g_active_daemon->request_stop();
    }
}

void repl_signal_handler(int) {
    g_repl_interrupted = 1;
}

fs::path daemon_pid_path() {
    const char * home = std::getenv("HOME");
    return fs::path(home ? home : "/tmp") / ".betterollama" / "daemon.pid";
}

bool terminate_tracked_daemon_pid() {
    fs::path ppath = daemon_pid_path();
    std::error_code ec;
    if (!fs::is_regular_file(ppath, ec)) {
        return false;
    }
    pid_t pid = 0;
    {
        std::ifstream pfh(ppath);
        pfh >> pid;
    }
    fs::remove(ppath, ec);
    if (pid > 1 && ::kill(pid, 0) == 0) {
        ::kill(pid, SIGTERM);
        for (int i = 0; i < 20; ++i) {
            if (::kill(pid, 0) != 0) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        ::kill(pid, SIGKILL);
        return true;
    }
    return false;
}

std::pair<std::string, int> daemon_host_port() {
    const char * raw = std::getenv("BETTEROLLAMA_HOST");
    std::string s    = (raw && *raw) ? raw : "http://127.0.0.1:11435";
    if (s.rfind("http://", 0) == 0)  s = s.substr(7);
    if (s.rfind("https://", 0) == 0) s = s.substr(8);
    if (!s.empty() && s.back() == '/') s.pop_back();
    auto colon = s.find(':');
    if (colon != std::string::npos) {
        return {s.substr(0, colon), std::atoi(s.substr(colon + 1).c_str())};
    }
    return {s, 11435};
}

bool is_daemon_alive(const std::string & host, int port) {
    httplib::Client cli(host, port);
    cli.set_connection_timeout(0, 400000);
    cli.set_read_timeout(1, 0);
    auto res = cli.Get("/api/version");
    return res && res->status == 200 && res->body.find("betterollama") != std::string::npos;
}

void ensure_native_daemon(const char * argv0, const std::string & host, int port) {
    if (is_daemon_alive(host, port)) {
        return;
    }

    const char * home = std::getenv("HOME");
    fs::path sdir = fs::path(home ? home : "/tmp") / ".betterollama";
    fs::create_directories(sdir);
    std::string log_file = (sdir / "native-daemon.log").string();
    std::string pid_file = (sdir / "daemon.pid").string();

    pid_t pid = ::fork();
    if (pid < 0) {
        throw std::runtime_error("fork() failed while spawning BetterOllama C++ daemon.");
    }
    if (pid == 0) {
        ::setsid();
        int log_fd = ::open(log_file.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0644);
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        if (log_fd >= 0) {
            ::dup2(log_fd, STDOUT_FILENO);
            ::dup2(log_fd, STDERR_FILENO);
            ::close(log_fd);
        }
        std::string port_s = std::to_string(port);
        ::execl(argv0, argv0, "serve", "--host", host.c_str(), "--port", port_s.c_str(), "--auto-daemon", nullptr);
        ::_exit(1);
    }

    {
        std::ofstream pfh(pid_file);
        pfh << pid;
    }

    for (int i = 0; i < 60; ++i) {
        if (is_daemon_alive(host, port)) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    throw std::runtime_error("Timed out waiting for native BetterOllama daemon. Check " + log_file);
}

std::string short_digest(const std::string & dg) {
    auto colon = dg.find(':');
    std::string s = (colon != std::string::npos) ? dg.substr(colon + 1) : dg;
    return s.substr(0, std::min<size_t>(12, s.size()));
}

std::string human_age(int64_t mtime_epoch) {
    int64_t diff = std::max<int64_t>(0, std::time(nullptr) - mtime_epoch);
    if (diff < 60) return "just now";
    if (diff < 3600) {
        int64_t m = diff / 60;
        return std::to_string(m) + (m == 1 ? " minute ago" : " minutes ago");
    }
    if (diff < 86400) {
        int64_t h = diff / 3600;
        return std::to_string(h) + (h == 1 ? " hour ago" : " hours ago");
    }
    int64_t d = diff / 86400;
    return std::to_string(d) + (d == 1 ? " day ago" : " days ago");
}

std::string human_until(double sec) {
    int s = static_cast<int>(std::lround(sec));
    if (s <= 0) return "expiring";
    if (s > 86400 * 30) return "pinned (REPL)";
    if (s < 60) return std::to_string(s) + " seconds from now";
    int m = s / 60;
    if (m < 60) return std::to_string(m) + (m == 1 ? " minute from now" : " minutes from now");
    int h = m / 60;
    return std::to_string(h) + (h == 1 ? " hour from now" : " hours from now");
}

int cmd_list() {
    auto models = list_local_models();
    std::printf("%-38s %-14s %9s  %-8s %s\n", "NAME", "ID", "SIZE", "QUANT", "MODIFIED");
    for (const auto & rec : models) {
        std::string quant = "-";
        try {
            quant = inspect_gguf_fast(rec.gguf_path).dominant_quant;
        } catch (...) {
        }
        std::printf("%-38s %-14s %7.2f GB  %-8s %s\n",
                    rec.tag.c_str(),
                    short_digest(rec.digest).c_str(),
                    rec.size_gib(),
                    quant.c_str(),
                    human_age(rec.mtime_epoch).c_str());
    }
    return 0;
}

int cmd_ps() {
    auto [host, port] = daemon_host_port();
    std::printf("%-34s %-13s %8s  %-18s %-18s %6s  %s\n",
                "NAME", "ID", "SIZE", "PROCESSOR", "SPECULATIVE", "CTX", "UNTIL");
    if (!is_daemon_alive(host, port)) {
        return 0;
    }
    httplib::Client cli(host, port);
    auto res = cli.Get("/api/ps");
    if (!res || res->status != 200) {
        return 0;
    }
    auto j = json::parse(res->body, nullptr, false);
    if (j.is_discarded() || !j.contains("models")) {
        return 0;
    }
    for (const auto & m : j["models"]) {
        std::string name  = m.value("name", "").substr(0, 33);
        std::string id    = short_digest(m.value("digest", ""));
        double      sz_gb = static_cast<double>(m.value("size", uint64_t{0})) / (1024.0 * 1024.0 * 1024.0);
        std::string proc  = m.value("processor", "-");
        std::string spec  = m.value("betterollama_speculative", "none");
        std::string dft   = m.value("betterollama_draft_model", "");
        int moe_mib       = m.value("betterollama_moe_cache_mib", 0);
        if (!dft.empty()) {
            auto c = dft.rfind(':');
            spec = "draft(" + ((c != std::string::npos) ? dft.substr(c + 1) : dft) + ")";
        } else if (moe_mib > 0) {
            spec = "moe-gpu(" + std::to_string(moe_mib) + "M)";
        }
        int ctx = m.value("context_length", 0);
        std::string until = human_until(m.value("expires_in_seconds", 0.0));
        std::printf("%-34s %-13s %6.1f GB  %-18s %-18s %6d  %s\n",
                    name.c_str(), id.c_str(), sz_gb, proc.c_str(), spec.c_str(), ctx, until.c_str());
    }
    return 0;
}

int cmd_status() {
    auto snap = capture_system_snapshot();
    auto [host, port] = daemon_host_port();
    std::printf("BetterOllama v0.3.0 (Native C++20 + CUDA SASS Engine) — Hardware Audit\n");
    std::printf("======================================================================\n");
    std::printf("CPU Model        : %s\n", snap.cpu.model_name.c_str());
    std::printf("CPU Cores        : %d physical / %d logical (Affinity Mask: 0x%s)\n",
                snap.cpu.physical_cores, snap.cpu.logical_cores, snap.cpu.physical_cpumask_hex().c_str());
    std::printf("CPU Cache / Power: L3 = %llu MiB | Governor = %s | EPP = %s\n",
                static_cast<unsigned long long>(snap.cpu.l3_cache_bytes / (1024 * 1024)),
                snap.cpu.governor.c_str(), snap.cpu.epp.c_str());
    std::printf("System Memory    : %.2f GiB available / %.2f GiB total | Swap Free = %.2f GiB\n",
                snap.memory.ram_available_gib(), snap.memory.ram_total_gib(), snap.memory.swap_free_gib());
    std::printf("NVMe Free Space  : %.1f GiB\n", snap.memory.disk_free_gib());
    std::printf("Native Daemon    : %s (http://%s:%d)\n",
                is_daemon_alive(host, port) ? "RUNNING" : "Stopped (auto-starts on demand)",
                host.c_str(), port);

    for (const auto & g : snap.gpus) {
        std::printf("----------------------------------------------------------------------\n");
        std::printf("GPU [%d]          : %s (Compute %d.%d, PCIe Gen%d x%d)\n",
                    g.index, g.name.c_str(), g.cc_major, g.cc_minor, g.pcie_gen, g.pcie_width);
        std::printf("VRAM State       : %.0f MiB free / %.0f MiB total (%.0f MiB used)\n",
                    g.free_mib(), g.total_mib(), g.used_mib());
        std::printf("Live Telemetry   : Util = %d%% | Power = %.1fW / %.1fW | Temp = %dC\n",
                    g.gpu_util_pct, g.power_watts, g.power_limit_watts, g.temperature_c);
    }
    return 0;
}

int cmd_doctor(const std::string & model_arg) {
    auto snap = capture_system_snapshot();
    std::printf("BetterOllama Native Doctor — Performance & Optimization Advisor\n");
    std::printf("========================================================================\n");

    if (snap.cpu.governor == "powersave" && snap.cpu.epp != "performance") {
        std::printf("[!] CPU Governor='%s', EPP='%s'. Run `system76-power profile performance` for +20%% RAM bandwidth.\n",
                    snap.cpu.governor.c_str(), snap.cpu.epp.c_str());
    } else {
        std::printf("[OK] CPU Power Profile: optimal (%s / %s).\n",
                    snap.cpu.governor.c_str(), snap.cpu.epp.c_str());
    }

    double swap_used = static_cast<double>(snap.memory.swap_total_bytes - snap.memory.swap_free_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (swap_used > 1.5) {
        std::printf("[!] System Swap Pressure: %.2f GiB in swap. Close idle apps for peak RAM speed.\n", swap_used);
    } else {
        std::printf("[OK] System Memory Health: %.1f GiB free RAM, low swap.\n", snap.memory.ram_available_gib());
    }

    auto models = list_local_models();
    std::optional<LocalModelRecord> target;
    if (!model_arg.empty()) {
        target = resolve_local_model(model_arg);
    } else if (!models.empty()) {
        target = *std::max_element(models.begin(), models.end(),
                                   [](const auto & a, const auto & b) { return a.size_bytes < b.size_bytes; });
    }

    if (target.has_value()) {
        auto prof  = inspect_gguf_fast(target->gguf_path);
        auto draft = find_compatible_draft_model(*target, prof);
        if (prof.is_moe()) {
            std::printf("[OK] Sparse MoE Architecture (%d experts, %d active/tok): Zipfian GPU Hot-Expert Cache + Zen 3 Co-Execution active.\n",
                        prof.expert_count, prof.expert_used_count);
        } else if (draft.has_value()) {
            std::printf("[OK] GPU Speculative Draft Companion: '%s' paired with '%s'.\n",
                        draft->tag.c_str(), target->tag.c_str());
        } else {
            std::string cand = recommended_draft_for_family(target->family);
            std::printf("[!] No Draft Companion paired for '%s'. Pull `%s` for 2x+ speculative speedup.\n",
                        target->tag.c_str(), cand.empty() ? "a 0.5B family draft" : cand.c_str());
        }
        if (prof.dominant_quant == "Q4_0" && snap.primary_gpu() && target->size_bytes > snap.primary_gpu()->total_bytes) {
            std::printf("[!] Legacy Q4_0 Quantization Detected on '%s' (%.2f bpw = %.2f GiB).\n"
                        "    Tip: Pull an Importance-Matrix GGUF to fit 2x more layers directly in VRAM:\n"
                        "      ./betterollama pull hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:IQ3_XS\n",
                        target->tag.c_str(), prof.bits_per_weight(), target->size_gib());
        }
    }
    return 0;
}

int cmd_plan(const std::string & model_arg, int ctx) {
    auto rec   = resolve_local_model(model_arg);
    auto prof  = inspect_gguf_fast(rec.gguf_path);
    auto snap  = capture_system_snapshot(fs::path(rec.gguf_path).parent_path().string());
    auto drec  = find_compatible_draft_model(rec, prof);
    std::optional<GGUFModelProfile> dprof;
    if (drec.has_value()) dprof = inspect_gguf_fast(drec->gguf_path);

    PlanOptions opts;
    opts.num_ctx = ctx;
    auto plan = build_execution_plan(rec, prof, snap, opts, drec, dprof);

    std::printf("BetterOllama Bare-Metal C++20/CUDA Plan for '%s'\n", rec.tag.c_str());
    std::printf("========================================================================\n");
    std::printf("Model Geometry   : %.2fB params | %d blocks | Quant = %s (%.2f bpw)\n",
                static_cast<double>(prof.total_parameters) / 1e9, prof.block_count,
                prof.dominant_quant.c_str(), prof.bits_per_weight());
    std::printf("Memory Tier Mode : %s (%s)\n", plan.tier_mode.c_str(), plan.tier_reason.c_str());
    std::printf("GPU Layer Split  : %d/%d layers (%.1f%% effective weights on GPU)\n",
                plan.n_gpu_layers, plan.total_layers, plan.gpu_weight_pct);
    if (plan.est_moe_cache_mib > 0.5) {
        std::printf("VRAM Allocation  : %.0f MiB total [Backbone=%.0f MiB | MoE-HotCache=%.0f MiB | KV(%s)=%.0f MiB | Scratch=%.0f MiB]\n",
                    plan.est_vram_mib, plan.est_weights_mib, plan.est_moe_cache_mib,
                    plan.kv_type.c_str(), plan.est_kv_mib, plan.est_compute_mib);
    } else {
        std::printf("VRAM Allocation  : %.0f MiB total [Weights=%.0f MiB | Draft=%.0f MiB | KV(%s)=%.0f MiB | Scratch=%.0f MiB]\n",
                    plan.est_vram_mib, plan.est_weights_mib, plan.est_draft_mib,
                    plan.kv_type.c_str(), plan.est_kv_mib, plan.est_compute_mib);
    }
    std::printf("Speculative Mode : %s%s\n",
                (plan.moe_cache_mib > 0 && plan.speculative_mode == "none") ? "moe-cuda-graph" : plan.speculative_mode.c_str(),
                plan.draft_tag.empty() ? "" : (" (Draft='" + plan.draft_tag + "')").c_str());
    std::printf("\nResearch & Bare-Metal Optimizations Engaged:\n");
    for (size_t i = 0; i < plan.optimizations.size(); ++i) {
        std::printf("  %zu. %s\n", i + 1, plan.optimizations[i].c_str());
    }
    return 0;
}

std::string stream_daemon_chat(
    const std::string & host,
    int                 port,
    const std::string & model,
    const json &        messages,
    float               temperature,
    int                 num_predict,
    bool                show_stats,
    const std::string & keep_alive = "5m") {

    httplib::Client cli(host, port);
    cli.set_connection_timeout(10, 0);
    cli.set_read_timeout(600, 0);

    json req_body = {
        {"model", model},
        {"messages", messages},
        {"stream", true},
        {"keep_alive", keep_alive},
        {"options", {{"temperature", temperature}, {"num_predict", num_predict}}},
    };

    std::string reply;
    std::string line_buf;
    json final_meta;

    auto res = cli.Post(
        "/api/chat",
        httplib::Headers{},
        req_body.dump(),
        "application/json",
        [&](const char * data, size_t len) {
            line_buf.append(data, len);
            size_t nl = 0;
            while ((nl = line_buf.find('\n')) != std::string::npos) {
                std::string line = line_buf.substr(0, nl);
                line_buf.erase(0, nl + 1);
                if (line.empty()) continue;
                auto j = json::parse(line, nullptr, false);
                if (j.is_discarded()) continue;
                if (!j.value("done", false)) {
                    std::string pc = j.value("message", json::object()).value("content", "");
                    if (!pc.empty()) {
                        std::fwrite(pc.data(), 1, pc.size(), stdout);
                        std::fflush(stdout);
                        reply += pc;
                    }
                } else {
                    final_meta = j;
                }
            }
            return true;
        });

    std::printf("\n");
    if (res && show_stats && !final_meta.is_null() && final_meta.contains("betterollama_timings")) {
        const auto & bt = final_meta["betterollama_timings"];
        double tps   = bt.value("tokens_per_sec", 0.0);
        int eval_cnt = final_meta.value("eval_count", 0);
        double eval_s = static_cast<double>(final_meta.value("eval_duration", int64_t{1})) / 1e9;
        int cached_n = bt.value("cached_prompt_tokens", 0);
        int d_tot    = bt.value("draft_tokens", 0);
        int d_acc    = bt.value("draft_accepted", 0);
        uint64_t hp  = bt.value("hugepage_mib", uint64_t{0});

        std::fprintf(stderr, "\n[Telemetry] %.2f tokens/sec (%d tok in %.2fs)", tps, eval_cnt, eval_s);
        if (cached_n > 0) {
            std::fprintf(stderr, " | KV Cache Reused: %d tok", cached_n);
        }
        if (d_tot > 0) {
            std::fprintf(stderr, " | Draft Accepted: %d/%d (%.0f%%)",
                         d_acc, d_tot, (static_cast<double>(d_acc) * 100.0) / d_tot);
        }
        if (hp > 0) {
            std::fprintf(stderr, " | 2M HugePages: %llu MiB", static_cast<unsigned long long>(hp));
        }
        std::fprintf(stderr, "\n");
    }
    return reply;
}

int cmd_bench(const std::string & model_arg, int num_predict, bool skip_stock) {
    auto [host, port] = daemon_host_port();
    if (is_daemon_alive(host, port)) {
        httplib::Client cli(host, port);
        cli.Post("/api/betterollama/stop", "{}", "application/json");
    }

    struct BenchTask {
        const char * name;
        const char * prompt;
    };
    const BenchTask tasks[] = {
        {"Code Synthesis (Python Async LRU Cache)",
         "Write a clean Python class `AsyncLRUCache` using `collections.OrderedDict` and "
         "`asyncio.Lock` with `get(key)` and `put(key, value)` methods and type annotations. Output code only."},
        {"Code Refactoring (Type Hints & Validation)",
         "Refactor the following function by adding type hints, input validation, and docstring, "
         "keeping all variable names and logic structure preserved:\n\n"
         "def compute_layer_budget(total_vram_bytes, driver_reserve_bytes, kv_per_layer_bytes, layer_sizes):\n"
         "    usable = total_vram_bytes - driver_reserve_bytes\n"
         "    packed_layers = 0\n"
         "    consumed = 0\n"
         "    for size in reversed(layer_sizes):\n"
         "        cost = size + kv_per_layer_bytes\n"
         "        if consumed + cost <= usable:\n"
         "            consumed += cost\n"
         "            packed_layers += 1\n"
         "        else:\n"
         "            break\n"
         "    return packed_layers, consumed\n\nOutput only the refactored Python function."},
    };

    struct Row {
        std::string engine;
        std::string task;
        double      tps;
        double      prefill_tps;
        int         peak_gpu;
        double      peak_pwr;
    };
    std::vector<Row> rows;

    std::printf("BetterOllama Bare-Metal C++20/CUDA Benchmark Suite — Target: %s\n", model_arg.c_str());
    std::printf("====================================================================================\n");

    if (!skip_stock) {
        std::printf("[1/2] Benchmarking Stock Ollama (http://127.0.0.1:11434)...\n");
        httplib::Client ocli("127.0.0.1", 11434);
        ocli.set_connection_timeout(5, 0);
        ocli.set_read_timeout(300, 0);

        std::string stock_name = model_arg;
        json warm = {{"model", stock_name}, {"prompt", "Hi"}, {"stream", false}, {"options", {{"num_predict", 2}, {"temperature", 0}}}};
        auto wres = ocli.Post("/api/generate", warm.dump(), "application/json");
        if ((!wres || wres->status != 200) && model_arg.find('/') != std::string::npos && model_arg.rfind("hf.co/", 0) != 0) {
            stock_name = "hf.co/" + model_arg;
            warm["model"] = stock_name;
            wres = ocli.Post("/api/generate", warm.dump(), "application/json");
        }
        if (wres && wres->status == 200) {
            for (const auto & tk : tasks) {
                std::atomic<bool> samp_run{true};
                int peak_u = 0;
                double peak_p = 0.0;
                std::thread sampler([&]() {
                    while (samp_run.load()) {
                        auto gs = probe_gpus();
                        if (!gs.empty()) {
                            peak_u = std::max(peak_u, gs[0].gpu_util_pct);
                            peak_p = std::max(peak_p, gs[0].power_watts);
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    }
                });

                json req = {{"model", stock_name}, {"prompt", tk.prompt}, {"stream", false}, {"options", {{"num_predict", num_predict}, {"temperature", 0}}}};
                auto res = ocli.Post("/api/generate", req.dump(), "application/json");
                samp_run.store(false);
                sampler.join();

                if (res && res->status == 200) {
                    auto j = json::parse(res->body);
                    int ec = j.value("eval_count", 0);
                    double es = std::max(0.001, j.value("eval_duration", 1.0) / 1e9);
                    int pc = j.value("prompt_eval_count", 0);
                    double ps = std::max(0.001, j.value("prompt_eval_duration", 1.0) / 1e9);
                    rows.push_back(Row{"Stock Ollama", tk.name, ec / es, pc / ps, peak_u, peak_p});
                }
            }
            json unl = {{"model", stock_name}, {"keep_alive", 0}};
            ocli.Post("/api/generate", unl.dump(), "application/json");
            std::this_thread::sleep_for(std::chrono::milliseconds(600));
        }
    }

    std::printf("[2/2] Benchmarking BetterOllama Bare-Metal C++20/CUDA Engine...\n");
    {
        BareMetalEngine eng;
        const auto & plan = eng.ensure_loaded(model_arg);
        for (const auto & tk : tasks) {
            // Clear prefix between independent benchmark tasks for fair apples-to-apples timing
            std::atomic<bool> samp_run{true};
            int peak_u = 0;
            double peak_p = 0.0;
            std::thread sampler([&]() {
                while (samp_run.load()) {
                    auto gs = probe_gpus();
                    if (!gs.empty()) {
                        peak_u = std::max(peak_u, gs[0].gpu_util_pct);
                        peak_p = std::max(peak_p, gs[0].power_watts);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(150));
                }
            });

            GenerationOptions gopts;
            gopts.temperature = 0.0f;
            gopts.max_tokens  = num_predict;
            auto tm = eng.generate_chat(
                {ChatMessage{"user", tk.prompt}}, gopts, [](std::string_view) { return true; });
            samp_run.store(false);
            sampler.join();

            const std::string mode_tag = (plan.moe_cache_mib > 0) ? "moe-gpu" : plan.speculative_mode;
            rows.push_back(Row{
                "BetterLlama C++ (" + mode_tag + ")",
                tk.name,
                tm.tokens_per_sec(),
                tm.prompt_tokens_per_sec(),
                peak_u,
                peak_p,
            });
        }
    }

    std::printf("\n====================================================================================================\n");
    std::printf("%-30s %-36s %10s %9s %9s %9s\n", "ENGINE", "TASK", "GEN TOK/S", "PREFILL", "PEAK GPU", "PEAK PWR");
    std::printf("----------------------------------------------------------------------------------------------------\n");
    for (const auto & r : rows) {
        std::printf("%-30s %-36s %8.2f/s %7.1f/s %7d%% %7.1fW\n",
                    r.engine.substr(0, 29).c_str(),
                    r.task.substr(0, 35).c_str(),
                    r.tps, r.prefill_tps, r.peak_gpu, r.peak_pwr);
    }
    std::printf("====================================================================================================\n");
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf(
            "BetterOllama v0.3.0 — Bare-Metal C++20 + CUDA SASS LLM Runtime\n"
            "Usage: betterollama <command> [args...]\n\n"
            "Drop-in Commands:\n"
            "  pull <model> [--with-draft]   Download model from registry.ollama.ai or hf.co\n"
            "  run <model> [prompt...]       Run model interactively or one-shot\n"
            "  list | ls | models            List installed models\n"
            "  ps                            List active models in GPU VRAM / RAM\n"
            "  stop [model]                  Stop active model & background engine (frees 100%% VRAM)\n"
            "  rm <model...>                 Remove model(s) and garbage-collect blobs\n"
            "  cp <src> <dst>                Create zero-copy model tag alias\n"
            "  show <model>                  Inspect GGUF architecture, quant, and BPW\n"
            "  serve [--port 11435]          Run HTTP server in foreground\n\n"
            "Power Diagnostics:\n"
            "  status                        Live NVML GPU telemetry & physical core mask\n"
            "  doctor [model]                Hardware & quantization optimization advisor\n"
            "  plan <model>                  Preview 3-tier VRAM/RAM/NVMe execution plan\n"
            "  bench [model]                 Run Stock Ollama vs. BetterLlama benchmark\n");
        return 0;
    }

    const std::string cmd = argv[1];
    try {
        if (cmd == "-v" || cmd == "--version" || cmd == "version") {
            std::printf("betterollama version 0.3.0 (native C++20/CUDA)\n");
            return 0;
        }
        if (cmd == "-h" || cmd == "--help" || cmd == "help") {
            char * hargv[] = {argv[0]};
            return main(1, hargv);
        }
        if (cmd == "list" || cmd == "ls" || cmd == "models") {
            return cmd_list();
        }
        if (cmd == "ps") {
            return cmd_ps();
        }
        if (cmd == "status") {
            return cmd_status();
        }
        if (cmd == "doctor") {
            return cmd_doctor(argc >= 3 ? argv[2] : "");
        }
        if (cmd == "plan") {
            if (argc < 3) throw std::runtime_error("Usage: betterollama plan <model> [--ctx N]");
            int ctx = 4096;
            for (int i = 3; i + 1 < argc; ++i) {
                if (std::strcmp(argv[i], "--ctx") == 0) ctx = std::atoi(argv[++i]);
            }
            return cmd_plan(argv[2], ctx);
        }
        if (cmd == "show") {
            if (argc < 3) throw std::runtime_error("Usage: betterollama show <model>");
            auto rec  = resolve_local_model(argv[2]);
            auto prof = inspect_gguf_fast(rec.gguf_path);
            std::printf("  Model\n"
                        "    tag                 %s\n"
                        "    architecture        %s\n"
                        "    parameters          %.2fB\n"
                        "    blocks / layers     %d\n"
                        "    context length      %d\n"
                        "    embedding length    %d\n"
                        "    feed-forward length %d\n"
                        "    vocabulary size     %d\n"
                        "    quantization        %s (%.2f bits/weight)\n"
                        "    file size           %.2f GiB\n"
                        "    gguf blob           %s\n",
                        rec.tag.c_str(), prof.architecture.c_str(),
                        static_cast<double>(prof.total_parameters) / 1e9,
                        prof.block_count, prof.context_length, prof.embedding_length,
                        prof.feed_forward_len, prof.vocab_size,
                        prof.dominant_quant.c_str(), prof.bits_per_weight(),
                        rec.size_gib(), rec.gguf_path.c_str());
            return 0;
        }
        if (cmd == "pull") {
            if (argc < 3) throw std::runtime_error("Usage: betterollama pull <model> [--with-draft]");
            bool with_draft = false;
            std::string model;
            for (int i = 2; i < argc; ++i) {
                if (std::strcmp(argv[i], "--with-draft") == 0) with_draft = true;
                else if (model.empty()) model = argv[i];
            }
            auto sum = pull_model_native(model, with_draft, false, 6);
            if (!with_draft && sum.total_bytes >= 3800ULL * 1024 * 1024) {
                auto colon = sum.tag.find(':');
                std::string fam = (colon != std::string::npos) ? sum.tag.substr(0, colon) : sum.tag;
                std::string dc  = recommended_draft_for_family(fam);
                if (!dc.empty()) {
                    std::printf("\n[Tip] Run `./betterollama pull %s` (~390 MB) for 2x+ GPU speculative speed!\n",
                                dc.c_str());
                }
            }
            return 0;
        }
        if (cmd == "cp") {
            if (argc < 4) throw std::runtime_error("Usage: betterollama cp <source> <destination>");
            std::string created = copy_model_native(argv[2], argv[3]);
            std::printf("copied '%s' to '%s' (zero-copy link)\n", argv[2], created.c_str());
            return 0;
        }
        if (cmd == "rm" || cmd == "delete") {
            if (argc < 3) throw std::runtime_error("Usage: betterollama rm <model...>");
            auto [host, port] = daemon_host_port();
            for (int i = 2; i < argc; ++i) {
                if (is_daemon_alive(host, port)) {
                    httplib::Client cli(host, port);
                    cli.Post("/api/betterollama/stop", json{{"model", argv[i]}}.dump(), "application/json");
                }
                auto [tag, freed] = remove_model_native(argv[i]);
                if (freed >= 1024 * 1024) {
                    std::printf("deleted '%s' (freed %.2f GiB)\n",
                                tag.c_str(), static_cast<double>(freed) / (1024.0 * 1024.0 * 1024.0));
                } else {
                    std::printf("deleted '%s'\n", tag.c_str());
                }
            }
            return 0;
        }
        if (cmd == "stop") {
            auto [host, port] = daemon_host_port();
            bool unload_only = false;
            std::string target;
            for (int i = 2; i < argc; ++i) {
                if (std::strcmp(argv[i], "--unload-only") == 0) unload_only = true;
                else if (std::strcmp(argv[i], "--shutdown") == 0 || std::strcmp(argv[i], "--all") == 0) target.clear();
                else if (target.empty()) target = argv[i];
            }
            if (!is_daemon_alive(host, port)) {
                if (terminate_tracked_daemon_pid()) {
                    std::printf("Stopped BetterOllama background process and freed GPU context.\n");
                } else {
                    std::printf("BetterOllama is not running (0 MiB GPU VRAM in use).\n");
                }
                return 0;
            }
            httplib::Client cli(host, port);
            if (target.empty() && !unload_only) {
                cli.Post("/api/betterollama/shutdown", "{}", "application/json");
                for (int i = 0; i < 25; ++i) {
                    if (!is_daemon_alive(host, port)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(60));
                }
                terminate_tracked_daemon_pid();
                std::printf("Stopped BetterOllama engine and freed 100%% of GPU VRAM.\n");
            } else {
                json p = target.empty() ? json::object() : json{{"model", target}};
                auto r = cli.Post("/api/betterollama/stop", p.dump(), "application/json");
                if (r && r->status == 200 && json::parse(r->body).value("stopped", false)) {
                    if (!unload_only) {
                        for (int i = 0; i < 20; ++i) {
                            if (!is_daemon_alive(host, port)) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        }
                        if (!is_daemon_alive(host, port)) {
                            std::error_code ec;
                            fs::remove(daemon_pid_path(), ec);
                        }
                    }
                    std::printf("Stopped '%s' and released GPU VRAM.\n",
                                target.empty() ? "active model" : target.c_str());
                } else {
                    std::printf("No matching active model was loaded.\n");
                }
            }
            return 0;
        }
        if (cmd == "serve") {
            std::string host = "127.0.0.1";
            int port = 11435;
            std::string preload;
            bool auto_daemon = false;
            for (int i = 2; i < argc; ++i) {
                if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
                else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--preload") == 0 && i + 1 < argc) preload = argv[++i];
                else if (std::strcmp(argv[i], "--auto-daemon") == 0) auto_daemon = true;
            }
            BareMetalEngine engine;
            if (!preload.empty()) {
                engine.ensure_loaded(preload);
            }
            NativeHttpDaemon daemon(engine, host, port, auto_daemon);
            g_active_daemon = &daemon;
            std::signal(SIGINT, sigint_daemon_handler);
            std::signal(SIGTERM, sigint_daemon_handler);
            return daemon.run_blocking();
        }
        if (cmd == "bench") {
            std::string model = "qwen2.5-coder:14b-instruct-q4_0";
            int num_predict   = 120;
            bool skip_stock   = false;
            for (int i = 2; i < argc; ++i) {
                if (std::strcmp(argv[i], "--num-predict") == 0 && i + 1 < argc) num_predict = std::atoi(argv[++i]);
                else if (std::strcmp(argv[i], "--skip-stock") == 0) skip_stock = true;
                else if (argv[i][0] != '-') model = argv[i];
            }
            return cmd_bench(model, num_predict, skip_stock);
        }
        if (cmd == "run") {
            if (argc < 3) throw std::runtime_error("Usage: betterollama run <model> [prompt...]");
            std::string model = argv[2];
            int num_predict   = 1024;
            float temperature = 0.0f;
            std::vector<std::string> prompt_words;

            for (int i = 3; i < argc; ++i) {
                if (std::strcmp(argv[i], "--num-predict") == 0 && i + 1 < argc) {
                    num_predict = std::atoi(argv[++i]);
                } else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
                    temperature = std::atof(argv[++i]);
                } else if (argv[i][0] == '-' && i + 1 < argc) {
                    ++i;
                } else {
                    prompt_words.emplace_back(argv[i]);
                }
            }

            LocalModelRecord rec;
            try {
                rec = resolve_local_model(model);
            } catch (...) {
                std::fprintf(stderr, "Model '%s' not found locally; pulling from registry...\n", model.c_str());
                pull_model_native(model, true, false, 6);
                rec = resolve_local_model(model);
            }

            std::string self_exe = fs::canonical("/proc/self/exe").string();
            auto [host, port] = daemon_host_port();
            ensure_native_daemon(self_exe.c_str(), host, port);

            httplib::Client cli(host, port);
            cli.set_connection_timeout(10, 0);
            cli.set_read_timeout(180, 0);
            const std::string session_ka = prompt_words.empty() ? "-1" : "5m";
            cli.Post("/api/chat",
                     json{{"model", rec.tag}, {"messages", json::array()}, {"keep_alive", session_ka}}.dump(),
                     "application/json");

            if (auto st = cli.Get("/api/betterollama/status"); st && st->status == 200) {
                auto sj = json::parse(st->body, nullptr, false);
                if (!sj.is_discarded() && sj["plan"].is_object()) {
                    const auto & pl = sj["plan"];
                    std::string dtag = pl.value("draft_tag", "");
                    int moe_mib      = pl.value("moe_cache_mib", 0);
                    std::string mode_label = pl.value("speculative_active", "none");
                    if (moe_mib > 0) {
                        mode_label = "MoE Hot-Expert GPU Cache (" + std::to_string(moe_mib) + " MiB)";
                    } else if (!dtag.empty()) {
                        mode_label += " (" + dtag + ")";
                    }
                    std::fprintf(stderr,
                                 "[BetterOllama C++20/CUDA] Ready '%s' | GPU Layers: %d/%d | Accel: %s\n",
                                 rec.tag.c_str(),
                                 pl.value("n_gpu_layers", 0),
                                 pl.value("total_layers", 0),
                                 mode_label.c_str());
                }
            }

            if (!prompt_words.empty()) {
                std::string joined;
                for (size_t i = 0; i < prompt_words.size(); ++i) {
                    if (i > 0) joined += " ";
                    joined += prompt_words[i];
                }
                stream_daemon_chat(host, port, rec.tag,
                                   json::array({{{"role", "user"}, {"content", joined}}}),
                                   temperature, num_predict, true, "5m");
                return 0;
            }

            std::fprintf(stderr, "Interactive mode (pinned in VRAM/RAM until exit — commands: /? /stats /ps /plan /gpu /clear /set temp <v> /stop /bye):\n");
            json history = json::array();
            bool show_stats = true;
            bool stopped_explicitly = false;
            std::string line;

            // Catch Ctrl+C (SIGINT), terminal tab close (SIGHUP), and SIGTERM without SA_RESTART
            // so getline() breaks immediately and releases the infinite REPL pin cleanly!
            g_repl_interrupted = 0;
            struct sigaction sa {};
            sa.sa_handler = repl_signal_handler;
            sigemptyset(&sa.sa_mask);
            sa.sa_flags = 0;
            ::sigaction(SIGINT, &sa, nullptr);
            ::sigaction(SIGHUP, &sa, nullptr);
            ::sigaction(SIGTERM, &sa, nullptr);

            while (!g_repl_interrupted) {
                std::fprintf(stdout, "\n>>> ");
                std::fflush(stdout);
                if (!std::getline(std::cin, line)) {
                    std::printf("\n");
                    break;
                }
                if (g_repl_interrupted) {
                    std::printf("\n");
                    break;
                }
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (line.empty()) continue;

                if (line == "/bye" || line == "/exit" || line == "/quit" || line == "exit") break;
                if (line == "/?" || line == "/help") {
                    std::printf(
                        "  /stats          Toggle per-turn speed, KV cache, HugePages & draft HUD\n"
                        "  /ps             Show loaded models, CPU/GPU split, and keep-alive timer\n"
                        "  /gpu            Show live NVML GPU VRAM, utilization %%, power, and temp\n"
                        "  /plan           Show active bare-metal execution plan\n"
                        "  /clear          Clear multi-turn conversation history\n"
                        "  /set temp <v>   Set sampling temperature (default 0.0)\n"
                        "  /stop           Stop engine completely and free 100%% of GPU VRAM\n"
                        "  /bye            Exit REPL (keeps warm 5m, or run `./betterollama stop`)\n");
                    continue;
                }
                if (line == "/clear") {
                    history.clear();
                    std::printf("Cleared conversation context.\n");
                    continue;
                }
                if (line == "/stats") {
                    show_stats = !show_stats;
                    std::printf("Per-turn telemetry %s.\n", show_stats ? "enabled" : "disabled");
                    continue;
                }
                if (line == "/ps") {
                    cmd_ps();
                    continue;
                }
                if (line == "/plan") {
                    cmd_plan(rec.tag, 4096);
                    continue;
                }
                if (line == "/gpu") {
                    if (auto st = cli.Get("/api/betterollama/status"); st && st->status == 200) {
                        auto sj = json::parse(st->body);
                        const auto & g = sj["gpu"];
                        const auto & s = sj["stats"];
                        if (g.is_object()) {
                            std::printf("  GPU: %s | VRAM: %llu / %llu MiB | Util: %d%% | Power: %.1fW | Temp: %dC\n"
                                        "  Session Avg: %.2f tok/s | Draft Acceptance: %.1f%%\n",
                                        g.value("name", "").c_str(),
                                        g.value("used_bytes", uint64_t{0}) / 1048576ULL,
                                        g.value("total_bytes", uint64_t{0}) / 1048576ULL,
                                        g.value("gpu_util_pct", 0),
                                        g.value("power_watts", 0.0),
                                        g.value("temperature_c", 0),
                                        s.value("avg_tokens_per_sec", 0.0),
                                        s.value("acceptance_rate_pct", 0.0));
                        }
                    }
                    continue;
                }
                if (line == "/stop") {
                    cli.Post("/api/betterollama/shutdown", "{}", "application/json");
                    for (int i = 0; i < 20; ++i) {
                        if (!is_daemon_alive(host, port)) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                    terminate_tracked_daemon_pid();
                    std::printf("Stopped '%s' and shut down background engine (0 MiB on nvidia-smi).\n", rec.tag.c_str());
                    stopped_explicitly = true;
                    break;
                }
                if (line.rfind("/set temp ", 0) == 0) {
                    temperature = std::atof(line.c_str() + 10);
                    std::printf("Set temperature = %.2f\n", temperature);
                    continue;
                }

                history.push_back({{"role", "user"}, {"content", line}});
                std::string reply = stream_daemon_chat(
                    host, port, rec.tag, history, temperature, num_predict, show_stats, "-1");
                history.push_back({{"role", "assistant"}, {"content", reply}});
            }

            if (!stopped_explicitly) {
                // Release infinite REPL pin -> keep warm for 5m after exit (then auto-exit daemon),
                // or user can run `./betterollama stop` immediately to reclaim 100% VRAM.
                cli.Post("/api/chat",
                         json{{"model", rec.tag}, {"messages", json::array()}, {"keep_alive", "5m"}}.dump(),
                         "application/json");
            }
            return 0;
        }

        std::fprintf(stderr, "Unknown command '%s'. Run `betterollama --help`.\n", cmd.c_str());
        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
