#include "http_daemon.hpp"
#include "gguf_fast_parser.hpp"
#include "hardware_nvml.hpp"
#include "registry_downloader.hpp"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

using json = nlohmann::json;

namespace betterollama {

namespace {

std::string iso_utc_now() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm gmt{};
    ::gmtime_r(&tt, &gmt);
    std::ostringstream oss;
    oss << std::put_time(&gmt, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

double parse_keep_alive_json(const json & j, double def_sec = 300.0) {
    if (!j.contains("keep_alive") || j["keep_alive"].is_null()) {
        return def_sec;
    }
    const auto & v = j["keep_alive"];
    if (v.is_number()) {
        double d = v.get<double>();
        return (d < 0.0) ? (86400.0 * 365.0) : d;
    }
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (s == "-1" || s == "forever") return 86400.0 * 365.0;
        if (s.empty()) return def_sec;
        char unit = s.back();
        double num = std::atof(s.c_str());
        if (unit == 'm' || unit == 'M') return num * 60.0;
        if (unit == 'h' || unit == 'H') return num * 3600.0;
        if (unit == 'd' || unit == 'D') return num * 86400.0;
        return num;
    }
    return def_sec;
}

json plan_to_json(const ExecutionPlan & p) {
    return json{
        {"target_tag", p.target_tag},
        {"target_gguf", p.target_gguf},
        {"draft_tag", p.draft_tag},
        {"tier_mode", p.tier_mode},
        {"tier_reason", p.tier_reason},
        {"num_ctx", p.num_ctx},
        {"batch_size", p.batch_size},
        {"ubatch_size", p.ubatch_size},
        {"kv_type", p.kv_type},
        {"n_gpu_layers", p.n_gpu_layers},
        {"total_layers", p.total_layers},
        {"moe_cache_mib", p.moe_cache_mib},
        {"n_cpu_moe", p.n_cpu_moe},
        {"speculative_active", p.speculative_mode},
        {"draft_max", p.draft_max},
        {"decode_threads", p.decode_threads},
        {"cpu_mask_hex", p.cpu_mask_hex},
        {"estimated_vram_mib", p.est_vram_mib},
        {"gpu_weight_ratio_pct", p.gpu_weight_pct},
        {"optimizations_applied", p.optimizations},
    };
}

} // namespace

NativeHttpDaemon::NativeHttpDaemon(
    BareMetalEngine & engine, std::string host, int port, bool auto_exit_on_idle)
    : engine_(engine), host_(std::move(host)), port_(port), auto_exit_on_idle_(auto_exit_on_idle) {}

NativeHttpDaemon::~NativeHttpDaemon() {
    request_stop();
}

void NativeHttpDaemon::request_stop() {
    running_.store(false);
    if (server_ptr_) {
        static_cast<httplib::Server *>(server_ptr_)->stop();
    }
}

int NativeHttpDaemon::run_blocking() {
    httplib::Server srv;
    server_ptr_ = &srv;
    running_.store(true);

    // Background idle keep-alive reaper + 45s non-blocking Anti-Swap HugePage Warmer
    // When spawned via `--auto-daemon`, automatically terminates the process once idle keep-alive
    // unloads the model (releasing the ~96 MiB CUDA primary context so nvidia-smi drops to 0 MiB!).
    std::thread reaper([this]() {
        bool saw_loaded_model = engine_.is_loaded();
        int  boot_idle_ticks  = 0;
        while (running_.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            if (engine_.is_loaded()) {
                saw_loaded_model = true;
                boot_idle_ticks  = 0;
            }
            engine_.maintain_residency();
            if (auto_exit_on_idle_ && !engine_.is_loaded()) {
                if (saw_loaded_model || ++boot_idle_ticks >= 90) {
                    request_stop();
                    break;
                }
            }
        }
    });

    srv.Get("/", [](const httplib::Request &, httplib::Response & res) {
        res.set_content("BetterOllama Native Engine is running\n", "text/plain");
    });

    srv.Get("/api/version", [](const httplib::Request &, httplib::Response & res) {
        json out = {{"version", "betterollama-native-0.3.0"}};
        res.set_content(out.dump(), "application/json");
    });

    auto handle_tags = [](bool oai_fmt, httplib::Response & res) {
        auto models = list_local_models();
        if (oai_fmt) {
            json arr = json::array();
            for (const auto & m : models) {
                arr.push_back({{"id", m.tag}, {"object", "model"}, {"owned_by", "betterollama-native"}});
            }
            res.set_content(json{{"object", "list"}, {"data", arr}}.dump(), "application/json");
            return;
        }
        json arr = json::array();
        for (const auto & m : models) {
            std::string quant = "-";
            std::string psize = "";
            try {
                auto pf = inspect_gguf_fast(m.gguf_path);
                quant = pf.dominant_quant;
                char b[32];
                std::snprintf(b, sizeof(b), "%.1fB", static_cast<double>(pf.total_parameters) / 1e9);
                psize = b;
            } catch (...) {
            }
            arr.push_back({
                {"name", m.tag},
                {"model", m.tag},
                {"size", m.size_bytes},
                {"digest", m.digest},
                {"mtime_epoch", m.mtime_epoch},
                {"details", {{"family", m.family}, {"format", "gguf"}, {"parameter_size", psize}, {"quantization_level", quant}}},
            });
        }
        res.set_content(json{{"models", arr}}.dump(), "application/json");
    };

    srv.Get("/api/tags", [handle_tags](const httplib::Request &, httplib::Response & res) {
        handle_tags(false, res);
    });
    srv.Get("/v1/models", [handle_tags](const httplib::Request &, httplib::Response & res) {
        handle_tags(true, res);
    });

    srv.Get("/api/ps", [this](const httplib::Request &, httplib::Response & res) {
        auto rec  = engine_.active_record();
        auto plan = engine_.active_plan();
        if (!rec.has_value() || !plan.has_value()) {
            res.set_content(json{{"models", json::array()}}.dump(), "application/json");
            return;
        }
        int gpu_pct = static_cast<int>(std::lround(plan->gpu_weight_pct));
        int cpu_pct = std::max(0, 100 - gpu_pct);
        json m = {
            {"name", rec->tag},
            {"model", rec->tag},
            {"size", rec->size_bytes},
            {"size_vram", static_cast<uint64_t>(plan->est_vram_mib * 1048576.0)},
            {"digest", rec->digest},
            {"context_length", plan->num_ctx},
            {"expires_in_seconds", engine_.expires_in_seconds()},
            {"processor", std::to_string(cpu_pct) + "%/" + std::to_string(gpu_pct) + "% CPU/GPU"},
            {"betterollama_speculative", plan->speculative_mode},
            {"betterollama_draft_model", plan->draft_tag},
            {"betterollama_moe_cache_mib", plan->moe_cache_mib},
            {"betterollama_gpu_layers", std::to_string(plan->n_gpu_layers) + "/" + std::to_string(plan->total_layers)},
            {"betterollama_avg_tps", engine_.avg_tps()},
        };
        res.set_content(json{{"models", json::array({m})}}.dump(), "application/json");
    });

    srv.Get("/api/betterollama/status", [this](const httplib::Request &, httplib::Response & res) {
        auto snap = capture_system_snapshot();
        auto rec  = engine_.active_record();
        auto plan = engine_.active_plan();
        json gpu_j = nullptr;
        if (const auto * g = snap.primary_gpu()) {
            gpu_j = {
                {"name", g->name},
                {"total_bytes", g->total_bytes},
                {"free_bytes", g->free_bytes},
                {"used_bytes", g->used_bytes},
                {"gpu_util_pct", g->gpu_util_pct},
                {"power_watts", g->power_watts},
                {"power_limit_watts", g->power_limit_watts},
                {"temperature_c", g->temperature_c},
            };
        }
        double acc_pct = (engine_.total_drafted() > 0)
                             ? (static_cast<double>(engine_.total_accepted()) * 100.0 /
                                static_cast<double>(engine_.total_drafted()))
                             : 0.0;
        json out = {
            {"healthy", true},
            {"engine", "c++20-cuda-baremetal"},
            {"active_model", rec.has_value() ? json(rec->tag) : json(nullptr)},
            {"expires_in_seconds", engine_.expires_in_seconds()},
            {"plan", plan.has_value() ? plan_to_json(*plan) : json(nullptr)},
            {"stats", {
                {"total_requests", engine_.total_requests()},
                {"total_tokens_generated", engine_.total_tokens()},
                {"avg_tokens_per_sec", engine_.avg_tps()},
                {"drafted_tokens", engine_.total_drafted()},
                {"accepted_tokens", engine_.total_accepted()},
                {"acceptance_rate_pct", acc_pct},
            }},
            {"gpu", gpu_j},
        };
        res.set_content(out.dump(), "application/json");
    });

    srv.Post("/api/betterollama/stop", [this](const httplib::Request & req, httplib::Response & res) {
        auto body = json::parse(req.body.empty() ? "{}" : req.body, nullptr, false);
        std::string target = (!body.is_discarded() && body.contains("model") && body["model"].is_string())
                                 ? body["model"].get<std::string>()
                                 : "";
        bool stopped = engine_.unload(target);
        res.set_content(json{{"stopped", stopped}}.dump(), "application/json");
        if (stopped && auto_exit_on_idle_ && !engine_.is_loaded()) {
            std::thread([this]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                request_stop();
            }).detach();
        }
    });

    srv.Post("/api/betterollama/shutdown", [this](const httplib::Request &, httplib::Response & res) {
        engine_.unload();
        res.set_content(json{{"shutdown", true}}.dump(), "application/json");
        std::thread([this]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            request_stop();
        }).detach();
    });

    srv.Post("/api/show", [](const httplib::Request & req, httplib::Response & res) {
        try {
            auto j    = json::parse(req.body);
            std::string name = j.value("name", j.value("model", ""));
            auto rec  = resolve_local_model(name);
            auto prof = inspect_gguf_fast(rec.gguf_path);
            json out  = {
                {"tag", rec.tag},
                {"digest", rec.digest},
                {"size_bytes", rec.size_bytes},
                {"gguf_path", rec.gguf_path},
                {"model_info", {
                    {"general.architecture", prof.architecture},
                    {"general.name", prof.name},
                    {"general.parameter_count", prof.total_parameters},
                    {"block_count", prof.block_count},
                    {"context_length", prof.context_length},
                    {"embedding_length", prof.embedding_length},
                    {"quantization", prof.dominant_quant},
                    {"bits_per_weight", prof.bits_per_weight()},
                }},
                {"system", rec.system_prompt},
                {"template", rec.chat_template},
            };
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 404;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    auto handle_ollama_infer = [this](const httplib::Request & req, httplib::Response & res, bool is_chat) {
        try {
            json body = json::parse(req.body);
            std::string model = body.value("model", "");
            double ka = parse_keep_alive_json(body, 300.0);
            if (ka <= 0.0) {
                engine_.unload(model);
                res.set_content(json{{"model", model}, {"done", true}, {"done_reason", "unload"}}.dump(), "application/json");
                return;
            }

            json options = body.value("options", json::object());
            PlanOptions popts;
            if (options.contains("num_ctx")) popts.num_ctx = options["num_ctx"].get<int>();
            if (options.contains("kv_cache_type")) popts.kv_cache_type = options["kv_cache_type"].get<std::string>();
            if (options.contains("speculative_mode")) popts.speculative_mode = options["speculative_mode"].get<std::string>();
            if (options.contains("draft_max")) popts.draft_max = options["draft_max"].get<int>();

            std::string explicit_draft = body.value("draft_model", "");
            auto t_load0 = std::chrono::steady_clock::now();
            const ExecutionPlan & plan = engine_.ensure_loaded(model, popts, explicit_draft, ka);
            int64_t load_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t_load0).count();

            std::vector<ChatMessage> msgs;
            if (is_chat) {
                for (const auto & m : body.value("messages", json::array())) {
                    msgs.push_back(ChatMessage{m.value("role", "user"), m.value("content", "")});
                }
            } else {
                std::string sys_p = body.value("system", "");
                std::string prm   = body.value("prompt", "");
                if (!prm.empty()) {
                    if (!sys_p.empty()) msgs.push_back(ChatMessage{"system", sys_p});
                    msgs.push_back(ChatMessage{"user", prm});
                }
            }

            if (msgs.empty()) {
                json warm = {{"model", plan.target_tag}, {"created_at", iso_utc_now()}, {"done", true}, {"done_reason", "load"}, {"load_duration", load_ns}};
                if (is_chat) warm["message"] = {{"role", "assistant"}, {"content", ""}};
                else warm["response"] = "";
                res.set_content(warm.dump(), "application/json");
                return;
            }

            GenerationOptions gopts;
            gopts.temperature = options.value("temperature", 0.0f);
            gopts.top_p       = options.value("top_p", 0.90f);
            gopts.max_tokens  = options.value("num_predict", 1024);

            bool stream = body.value("stream", true);
            std::string tag_copy = plan.target_tag;

            if (!stream) {
                std::string accum;
                GenerationTimings tm = engine_.generate_chat(
                    msgs, gopts, [&](std::string_view pc) { accum.append(pc); return true; }, ka);
                int64_t eval_ns   = static_cast<int64_t>(tm.predicted_ms * 1e6);
                int64_t prompt_ns = static_cast<int64_t>(tm.prompt_ms * 1e6);
                json out = {
                    {"model", tag_copy},
                    {"created_at", iso_utc_now()},
                    {"done", true},
                    {"done_reason", "stop"},
                    {"total_duration", load_ns + prompt_ns + eval_ns},
                    {"load_duration", load_ns},
                    {"prompt_eval_count", tm.prompt_tokens},
                    {"prompt_eval_duration", prompt_ns},
                    {"eval_count", tm.predicted_tokens},
                    {"eval_duration", eval_ns},
                    {"betterollama_timings", {
                        {"tokens_per_sec", tm.tokens_per_sec()},
                        {"prompt_tokens_per_sec", tm.prompt_tokens_per_sec()},
                        {"cached_prompt_tokens", tm.cached_prompt_tokens},
                        {"draft_tokens", tm.draft_proposed},
                        {"draft_accepted", tm.draft_accepted},
                        {"hugepage_mib", tm.hugepage_bytes / (1024 * 1024)},
                    }},
                };
                if (is_chat) out["message"] = {{"role", "assistant"}, {"content", accum}};
                else out["response"] = accum;
                res.set_content(out.dump(), "application/json");
                return;
            }

            // Direct Zero-Proxy C++ Chunked NDJSON Streaming!
            res.set_chunked_content_provider(
                "application/x-ndjson",
                [this, msgs, gopts, ka, load_ns, is_chat, tag_copy](size_t, httplib::DataSink & sink) {
                    GenerationTimings tm = engine_.generate_chat(
                        msgs,
                        gopts,
                        [&](std::string_view pc) {
                            json chunk = {
                                {"model", tag_copy},
                                {"created_at", iso_utc_now()},
                                {"done", false},
                            };
                            if (is_chat) chunk["message"] = {{"role", "assistant"}, {"content", std::string(pc)}};
                            else chunk["response"] = std::string(pc);
                            std::string line = chunk.dump() + "\n";
                            return sink.write(line.data(), line.size());
                        },
                        ka);

                    int64_t eval_ns   = static_cast<int64_t>(tm.predicted_ms * 1e6);
                    int64_t prompt_ns = static_cast<int64_t>(tm.prompt_ms * 1e6);
                    json fin = {
                        {"model", tag_copy},
                        {"created_at", iso_utc_now()},
                        {"done", true},
                        {"done_reason", "stop"},
                        {"total_duration", load_ns + prompt_ns + eval_ns},
                        {"load_duration", load_ns},
                        {"prompt_eval_count", tm.prompt_tokens},
                        {"prompt_eval_duration", prompt_ns},
                        {"eval_count", tm.predicted_tokens},
                        {"eval_duration", eval_ns},
                        {"betterollama_timings", {
                            {"tokens_per_sec", tm.tokens_per_sec()},
                            {"prompt_tokens_per_sec", tm.prompt_tokens_per_sec()},
                            {"cached_prompt_tokens", tm.cached_prompt_tokens},
                            {"draft_tokens", tm.draft_proposed},
                            {"draft_accepted", tm.draft_accepted},
                            {"hugepage_mib", tm.hugepage_bytes / (1024 * 1024)},
                        }},
                    };
                    if (is_chat) fin["message"] = {{"role", "assistant"}, {"content", ""}};
                    else fin["response"] = "";
                    std::string fline = fin.dump() + "\n";
                    sink.write(fline.data(), fline.size());
                    sink.done();
                    return true;
                });
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    };

    srv.Post("/api/generate", [handle_ollama_infer](const httplib::Request & req, httplib::Response & res) {
        handle_ollama_infer(req, res, false);
    });
    srv.Post("/api/chat", [handle_ollama_infer](const httplib::Request & req, httplib::Response & res) {
        handle_ollama_infer(req, res, true);
    });

    // OpenAI v1 Chat Completions (both non-streaming and SSE streaming)
    srv.Post("/v1/chat/completions", [this](const httplib::Request & req, httplib::Response & res) {
        try {
            json body = json::parse(req.body);
            std::string model = body.value("model", "");
            const ExecutionPlan & plan = engine_.ensure_loaded(model);
            std::string tag_copy = plan.target_tag;

            std::vector<ChatMessage> msgs;
            for (const auto & m : body.value("messages", json::array())) {
                msgs.push_back(ChatMessage{m.value("role", "user"), m.value("content", "")});
            }

            GenerationOptions gopts;
            gopts.temperature = body.value("temperature", 0.0f);
            gopts.top_p       = body.value("top_p", 0.90f);
            gopts.max_tokens  = body.value("max_tokens", 1024);

            bool stream = body.value("stream", false);
            if (!stream) {
                std::string accum;
                GenerationTimings tm = engine_.generate_chat(
                    msgs, gopts, [&](std::string_view pc) { accum.append(pc); return true; });
                json out = {
                    {"id", "chatcmpl-betterollama"},
                    {"object", "chat.completion"},
                    {"created", std::time(nullptr)},
                    {"model", tag_copy},
                    {"choices", json::array({{
                        {"index", 0},
                        {"message", {{"role", "assistant"}, {"content", accum}}},
                        {"finish_reason", "stop"},
                    }})},
                    {"usage", {
                        {"prompt_tokens", tm.prompt_tokens},
                        {"completion_tokens", tm.predicted_tokens},
                        {"total_tokens", tm.prompt_tokens + tm.predicted_tokens},
                    }},
                };
                res.set_content(out.dump(), "application/json");
                return;
            }

            res.set_chunked_content_provider(
                "text/event-stream",
                [this, msgs, gopts, tag_copy](size_t, httplib::DataSink & sink) {
                    engine_.generate_chat(
                        msgs,
                        gopts,
                        [&](std::string_view pc) {
                            json ev = {
                                {"id", "chatcmpl-betterollama"},
                                {"object", "chat.completion.chunk"},
                                {"model", tag_copy},
                                {"choices", json::array({{
                                    {"index", 0},
                                    {"delta", {{"content", std::string(pc)}}},
                                    {"finish_reason", nullptr},
                                }})},
                            };
                            std::string line = "data: " + ev.dump() + "\n\n";
                            return sink.write(line.data(), line.size());
                        });
                    const char * done_s = "data: [DONE]\n\n";
                    sink.write(done_s, std::strlen(done_s));
                    sink.done();
                    return true;
                });
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    std::cout << "[BetterOllama Native C++20/CUDA] Listening on http://" << host_ << ":" << port_ << std::endl;
    bool ok = srv.listen(host_, port_);
    running_.store(false);
    server_ptr_ = nullptr;
    if (reaper.joinable()) {
        reaper.join();
    }
    return ok ? 0 : 1;
}

} // namespace betterollama
