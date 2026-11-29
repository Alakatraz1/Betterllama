"""Full Drop-In Ollama Replacement CLI + Power Diagnostics for BetterOllama.

Supports every everyday Ollama command (`pull`, `list`/`ls`, `ps`, `stop`, `rm`,
`cp`, `show`, `run`, `serve`) backed by an auto-spawning persistent daemon, plus
exclusive BetterOllama power commands (`doctor`, `plan`, `bench`, `status`,
`build-engine`) and interactive REPL slash commands (`/stats`, `/ps`, `/plan`,
`/gpu`, `/clear`, `/set`, `/bye`).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from betterollama import __version__
from betterollama.benchmark import benchmark_betterollama, benchmark_stock_ollama
from betterollama.daemon_client import (
    ensure_daemon_running,
    get_daemon_url,
    is_daemon_running,
    request_json,
    shutdown_daemon,
)
from betterollama.gguf_inspector import inspect_gguf
from betterollama.hardware import capture_system_snapshot
from betterollama.ollama_store import (
    find_compatible_draft_model,
    list_local_models,
    resolve_model,
)
from betterollama.planner import PlanOptions, build_execution_plan
from betterollama.registry import (
    RECOMMENDED_DRAFT_COMPANIONS,
    copy_model,
    parse_ollama_identifier,
    pull_model,
    remove_model,
)
from betterollama.runner import EngineSupervisor, release_stock_ollama_vram
from betterollama.server import BetterOllamaServer


def _human_age(mtime_ts: float) -> str:
    delta = max(0, int(time.time() - mtime_ts))
    if delta < 60:
        return "just now"
    if delta < 3600:
        m = delta // 60
        return f"{m} minute{'s' if m != 1 else ''} ago"
    if delta < 86400:
        h = delta // 3600
        return f"{h} hour{'s' if h != 1 else ''} ago"
    d = delta // 86400
    return f"{d} day{'s' if d != 1 else ''} ago"


def _human_until(sec: float) -> str:
    sec_i = int(round(sec))
    if sec_i <= 0:
        return "expiring"
    if sec_i > 86400 * 30:
        return "forever"
    if sec_i < 60:
        return f"{sec_i} seconds from now"
    m = sec_i // 60
    if m < 60:
        return f"{m} minute{'s' if m != 1 else ''} from now"
    h = m // 60
    return f"{h} hour{'s' if h != 1 else ''} from now"


def _short_id(digest: str) -> str:
    if ":" in digest:
        return digest.split(":", 1)[1][:12]
    return digest[:12]


def _cmd_list(_args: argparse.Namespace) -> int:
    models = list_local_models()
    if not models:
        print("NAME    ID    SIZE    QUANT    MODIFIED")
        return 0

    print(f"{'NAME':<38} {'ID':<14} {'SIZE':>9}  {'QUANT':<8} {'MODIFIED'}")
    for rec in models:
        quant = "-"
        try:
            prof = inspect_gguf(rec.gguf_path)
            quant = prof.dominant_quant
        except Exception:
            pass
        try:
            age = _human_age(os.path.getmtime(rec.gguf_path))
        except OSError:
            age = "-"
        print(
            f"{rec.tag:<38} {_short_id(rec.digest):<14} {rec.size_gib:>7.2f} GB  {quant:<8} {age}"
        )
    return 0


def _cmd_ps(_args: argparse.Namespace) -> int:
    url = get_daemon_url()
    if not is_daemon_running(url):
        print("NAME    ID    SIZE    PROCESSOR    SPECULATIVE    CONTEXT    UNTIL")
        return 0

    data = request_json("GET", "/api/ps", base_url=url, auto_start=False)
    models = data.get("models", [])
    print(
        f"{'NAME':<34} {'ID':<13} {'SIZE':>8}  {'PROCESSOR':<18} {'SPECULATIVE':<18} {'CTX':>6}  {'UNTIL'}"
    )
    for m in models:
        name = m.get("name", "")[:33]
        mid = _short_id(m.get("digest", ""))
        sz_gb = float(m.get("size", 0)) / (1024**3)
        proc = m.get("processor", "-")
        spec = m.get("betterollama_speculative", "none")
        draft = m.get("betterollama_draft_model")
        if draft:
            spec = f"draft({draft.split(':')[-1]})"
        ctx = int(m.get("context_length", 0))
        until = _human_until(float(m.get("expires_in_seconds", 0.0)))
        print(
            f"{name:<34} {mid:<13} {sz_gb:>6.1f} GB  {proc:<18} {spec:<18} {ctx:>6d}  {until}"
        )
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    res = pull_model(args.model, with_draft=args.with_draft, quiet=False)
    # Suggest smart draft companion if user pulled a large >=4GB model without --with-draft
    if not args.with_draft and res.total_bytes >= 3.8 * (1024**3):
        _, name, _ = parse_ollama_identifier(res.tag)
        cand = RECOMMENDED_DRAFT_COMPANIONS.get(name.lower())
        if cand:
            existing_tags = {m.tag for m in list_local_models()}
            if cand not in existing_tags:
                print(
                    f"\n[Tip] Run `./betterollama pull {cand}` (~390 MB) to unlock 2x+ faster "
                    "GPU-resident speculative decoding for this model!"
                )
    return 0


def _cmd_stop(args: argparse.Namespace) -> int:
    url = get_daemon_url()
    if args.shutdown:
        if shutdown_daemon(url):
            print("Stopped BetterOllama background daemon and freed all GPU VRAM.")
        else:
            print("BetterOllama background daemon is not running.")
        return 0

    if not is_daemon_running(url):
        print("No models are currently loaded in BetterOllama.")
        return 0

    target = None if (args.all or not args.model) else args.model
    res = request_json(
        "POST", "/api/betterollama/stop", payload={"model": target}, base_url=url, auto_start=False
    )
    if res.get("stopped"):
        label = target or "active model"
        print(f"Stopped '{label}' and released GPU VRAM.")
    else:
        print("No matching active model was loaded.")
    return 0


def _cmd_rm(args: argparse.Namespace) -> int:
    url = get_daemon_url()
    rc = 0
    for ident in args.models:
        if is_daemon_running(url):
            try:
                request_json(
                    "POST",
                    "/api/betterollama/stop",
                    payload={"model": ident},
                    base_url=url,
                    auto_start=False,
                )
            except Exception:
                pass
        try:
            tag, freed = remove_model(ident)
            freed_str = (
                f" (freed {freed / (1024**3):.2f} GiB)"
                if freed >= 1024**2
                else ""
            )
            print(f"deleted '{tag}'{freed_str}")
        except (FileNotFoundError, PermissionError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            rc = 1
    return rc


def _cmd_cp(args: argparse.Namespace) -> int:
    created = copy_model(args.source, args.destination)
    print(f"copied '{args.source}' to '{created}' (zero-copy manifest link)")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    rec = resolve_model(args.model)
    prof = inspect_gguf(rec.gguf_path)
    print(f"  Model")
    print(f"    tag                 {rec.tag}")
    print(f"    architecture        {prof.architecture}")
    print(f"    parameters          {prof.total_parameters / 1e9:.2f}B")
    print(f"    blocks / layers     {prof.block_count}")
    print(f"    context length      {prof.context_length}")
    print(f"    embedding length    {prof.embedding_length}")
    print(f"    feed-forward length {prof.feed_forward_length}")
    print(f"    vocabulary size     {prof.vocab_size}")
    print(f"    quantization        {prof.dominant_quant} ({prof.bits_per_weight:.2f} bits/weight)")
    print(f"    file size           {rec.size_gib:.2f} GiB")
    print(f"    gguf blob           {rec.gguf_path}")
    if rec.system_prompt:
        print(f"\n  System Prompt\n    {rec.system_prompt.strip()}")
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    snap = capture_system_snapshot()
    print(f"BetterOllama v{__version__} — System & Hardware Topology Audit")
    print("=" * 68)
    print(f"CPU Model        : {snap.cpu.model_name}")
    print(
        f"CPU Cores        : {snap.cpu.physical_cores} physical / {snap.cpu.logical_cores} logical "
        f"(Decode Affinity Mask: 0x{snap.cpu.physical_cpumask_hex.lstrip('0') or '0'})"
    )
    print(
        f"CPU Cache / Power: L3 = {snap.cpu.l3_cache_bytes // (1024*1024)} MiB | "
        f"Governor = {snap.cpu.governor} | EPP = {snap.cpu.epp}"
    )
    print(
        f"System Memory    : {snap.memory.ram_available_gib:.2f} GiB available / "
        f"{snap.memory.ram_total_gib:.2f} GiB total | Swap Free = {snap.memory.swap_free_gib:.2f} GiB"
    )
    print(f"NVMe Free Space  : {snap.memory.disk_free_gib:.1f} GiB")
    print(
        f"Daemon State     : {'RUNNING (' + get_daemon_url() + ')' if is_daemon_running() else 'Stopped (auto-starts on demand)'}"
    )

    if not snap.gpus:
        print("Discrete GPU     : None detected (CPU + NVMe mode)")
    else:
        for g in snap.gpus:
            print("-" * 68)
            print(
                f"GPU [{g.index}]          : {g.name} (Compute {g.compute_capability[0]}.{g.compute_capability[1]}, "
                f"PCIe Gen{g.pcie_gen} x{g.pcie_width})"
            )
            print(
                f"VRAM State       : {g.free_mib:.0f} MiB free / {g.total_mib:.0f} MiB total "
                f"({g.used_mib:.0f} MiB used)"
            )
            print(
                f"Live Telemetry   : Util = {g.gpu_util_pct}% | Power = {g.power_watts:.1f}W / "
                f"{g.power_limit_watts:.1f}W | Temp = {g.temperature_c}C"
            )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    snap = capture_system_snapshot()
    print(f"BetterOllama Doctor — Performance & Optimization Advisor")
    print("=" * 72)
    findings = 0

    if snap.cpu.governor == "powersave" and snap.cpu.epp not in ("performance",):
        findings += 1
        print(
            f"[!] CPU Power Scaling: Governor='{snap.cpu.governor}', EPP='{snap.cpu.epp}'.\n"
            "    Fix: Switch power profile to Performance (`system76-power profile performance`)\n"
            "    for +15-25% higher DDR4 memory read bandwidth on hybrid models."
        )
    else:
        print(f"[OK] CPU Power Profile: optimal ({snap.cpu.governor} / {snap.cpu.epp}).")

    swap_used_gib = (snap.memory.swap_total_bytes - snap.memory.swap_free_bytes) / (1024**3)
    if swap_used_gib > 1.5:
        findings += 1
        print(
            f"[!] System Swap Pressure: {swap_used_gib:.2f} GiB currently in swap.\n"
            "    Close heavy background browsers/apps to keep hybrid weights 100% in fast RAM."
        )
    else:
        print(f"[OK] System Memory Health: {snap.memory.ram_available_gib:.1f} GiB free RAM, low swap.")

    models = list_local_models()
    target_rec = None
    if args.model:
        target_rec = resolve_model(args.model)
    elif models:
        target_rec = max(models, key=lambda r: r.size_bytes)

    if target_rec is not None:
        prof = inspect_gguf(target_rec.gguf_path)
        draft = find_compatible_draft_model(
            target=target_rec, target_arch=prof.architecture, target_vocab_size=prof.vocab_size
        )
        if draft:
            print(
                f"[OK] GPU Speculative Draft Companion: '{draft.tag}' paired with '{target_rec.tag}'."
            )
        else:
            findings += 1
            cand = RECOMMENDED_DRAFT_COMPANIONS.get(target_rec.family.split("/")[-1].lower())
            hint = f"`./betterollama pull {cand}`" if cand else "a 0.5B-1B same-family model"
            print(
                f"[!] No Draft Model Paired for '{target_rec.tag}'.\n"
                f"    Fix: Pull {hint} to enable 2x+ faster Dovetail GPU speculative decoding!"
            )

        if prof.dominant_quant == "Q4_0" and snap.primary_gpu and target_rec.size_bytes > snap.primary_gpu.total_bytes:
            findings += 1
            print(
                f"[!] Legacy Quantization Detected on '{target_rec.tag}': Q4_0 ({prof.bits_per_weight:.2f} bpw = {target_rec.size_gib:.2f} GiB).\n"
                "    Upgrade Tip: Pulling an Importance-Matrix quantized GGUF shrinks weights by ~35%\n"
                "    while preserving ~95% coding accuracy, fitting 2x more layers directly in VRAM:\n"
                "      ./betterollama pull hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:IQ3_M"
            )

    if findings == 0:
        print("\nAll hardware and model checks look optimal!")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    rec = resolve_model(args.model)
    prof = inspect_gguf(rec.gguf_path)
    snap = capture_system_snapshot(storage_path=os.path.dirname(rec.gguf_path))

    draft_rec = None
    draft_prof = None
    if args.speculative != "off":
        if args.draft_model:
            draft_rec = resolve_model(args.draft_model)
            draft_prof = inspect_gguf(draft_rec.gguf_path)
        else:
            draft_rec = find_compatible_draft_model(
                target=rec, target_arch=prof.architecture, target_vocab_size=prof.vocab_size
            )
            if draft_rec:
                draft_prof = inspect_gguf(draft_rec.gguf_path)

    opts = PlanOptions(
        num_ctx=args.ctx,
        kv_cache_type=args.kv_type,
        speculative_mode=args.speculative,
        tensor_mode=args.tensor_mode,
        draft_max=args.draft_max,
    )
    plan = build_execution_plan(
        target_tag=rec.tag,
        target_profile=prof,
        system=snap,
        options=opts,
        draft_tag=draft_rec.tag if draft_rec else None,
        draft_profile=draft_prof,
    )

    print(f"BetterOllama Execution Plan for '{rec.tag}'")
    print("=" * 72)
    print(
        f"Model Geometry   : {prof.total_parameters / 1e9:.2f}B params | {prof.block_count} blocks | "
        f"Quant = {prof.dominant_quant} ({prof.bits_per_weight:.2f} bpw)"
    )
    print(f"Memory Tier Mode : {plan.tier_mode} ({plan.safety.reason if plan.safety else ''})")
    print(
        f"GPU Layer Split  : {plan.n_gpu_layers}/{plan.total_layers} layers ({plan.gpu_weight_ratio_pct:.1f}% weights on GPU)"
    )
    print(
        f"VRAM Allocation  : {plan.estimated_vram_mib:.0f} MiB total "
        f"[Weights={plan.estimated_vram_weights_mib:.0f} MiB | Draft={plan.estimated_vram_draft_mib:.0f} MiB | "
        f"KV({plan.kv_type_k})={plan.estimated_vram_kv_mib:.0f} MiB | Scratch={plan.estimated_vram_compute_mib:.0f} MiB]"
    )
    print(
        f"Speculative Mode : {plan.speculative_active}"
        + (f" (Draft='{plan.draft_tag}', draft_max={plan.draft_max})" if plan.draft_tag else "")
    )
    print(f"Tensor Overrides : {', '.join(plan.tensor_overrides) if plan.tensor_overrides else 'None'}")
    print("\nResearch Optimizations Engaged:")
    for idx, opt in enumerate(plan.optimizations_applied, 1):
        print(f"  {idx}. {opt}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    opts = PlanOptions(
        num_ctx=args.ctx,
        kv_cache_type=args.kv_type,
        speculative_mode=args.speculative,
        tensor_mode=args.tensor_mode,
        draft_max=args.draft_max,
    )
    supervisor = EngineSupervisor(default_options=opts)

    if args.preload:
        print(f"[BetterOllama] Preloading model '{args.preload}'...")
        plan = supervisor.ensure_loaded(args.preload, explicit_draft=args.draft_model)
        print(
            f"[BetterOllama] Ready: {plan.n_gpu_layers}/{plan.total_layers} GPU layers | "
            f"Speculative={plan.speculative_active} | Tier={plan.tier_mode}"
        )

    async def _run() -> None:
        stop_ev = asyncio.Event()
        srv = BetterOllamaServer(
            supervisor=supervisor,
            host=args.host,
            port=args.port,
            on_shutdown=stop_ev.set,
        )
        server = await srv.start()
        print(
            f"[BetterOllama] Drop-in Ollama + OpenAI server listening on http://{args.host}:{args.port}",
            flush=True,
        )
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop_ev.set)
        await stop_ev.wait()
        server.close()
        await server.wait_closed()
        supervisor.close()

    try:
        asyncio.run(_run())
    finally:
        supervisor.close()
    return 0


def _stream_daemon_chat(
    daemon_url: str,
    model: str,
    messages: List[Dict[str, str]],
    options: Dict[str, Any],
    draft_model: Optional[str] = None,
    show_telemetry: bool = True,
) -> str:
    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": options,
    }
    if draft_model:
        body["draft_model"] = draft_model

    req = urllib.request.Request(
        f"{daemon_url}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    collected: List[str] = []
    final_meta: Dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            obj = json.loads(line)
            msg = obj.get("message") or {}
            piece = msg.get("content", "")
            if piece and not obj.get("done"):
                sys.stdout.write(piece)
                sys.stdout.flush()
                collected.append(piece)
            if obj.get("done"):
                final_meta = obj

    print()
    if show_telemetry and final_meta:
        bo = final_meta.get("betterollama_timings") or {}
        eval_cnt = int(final_meta.get("eval_count", 0))
        eval_s = max(0.001, float(final_meta.get("eval_duration", 1)) / 1e9)
        tps = float(bo.get("tokens_per_sec") or (eval_cnt / eval_s))
        cached_n = int(bo.get("cached_prompt_tokens", 0))
        draft_n = int(bo.get("draft_tokens", 0))
        draft_acc = int(bo.get("draft_accepted", 0))

        parts = [f"{tps:.2f} tokens/sec ({eval_cnt} tok in {eval_s:.2f}s)"]
        if cached_n > 0:
            parts.append(f"KV Cache Reused: {cached_n} tok")
        if draft_n > 0:
            parts.append(f"Draft Accepted: {draft_acc}/{draft_n} ({draft_acc*100.0/draft_n:.0f}%)")
        print(f"\n[Telemetry] " + " | ".join(parts), file=sys.stderr)

    return "".join(collected)


def _cmd_run(args: argparse.Namespace) -> int:
    # Auto-pull if model isn't installed locally yet — exact `ollama run` UX!
    try:
        rec = resolve_model(args.model)
    except FileNotFoundError:
        print(f"Model '{args.model}' not found locally; pulling from registry...", file=sys.stderr)
        pull_model(args.model, with_draft=True, quiet=False)
        rec = resolve_model(args.model)

    daemon_url = ensure_daemon_running()

    options: Dict[str, Any] = {
        "temperature": args.temperature,
        "num_predict": args.num_predict,
    }
    if args.ctx != 4096:
        options["num_ctx"] = args.ctx
    if args.kv_type != "auto":
        options["kv_cache_type"] = args.kv_type
    if args.speculative != "auto":
        options["speculative_mode"] = args.speculative
    if args.tensor_mode != "auto":
        options["tensor_mode"] = args.tensor_mode
    if args.draft_max != 5:
        options["draft_max"] = args.draft_max

    # Warmup / ensure model loaded via persistent background daemon
    warm_payload: Dict[str, Any] = {
        "model": rec.tag,
        "messages": [],
        "options": options,
    }
    if args.draft_model:
        warm_payload["draft_model"] = args.draft_model
    request_json("POST", "/api/chat", payload=warm_payload, base_url=daemon_url)

    status = request_json("GET", "/api/betterollama/status", base_url=daemon_url, auto_start=False)
    plan = status.get("plan") or {}
    draft_info = f" ({plan.get('draft_tag')})" if plan.get("draft_tag") else ""
    print(
        f"[BetterOllama] Ready '{rec.tag}' | GPU Layers: {plan.get('n_gpu_layers')}/{plan.get('total_layers')} "
        f"| Speculative: {plan.get('speculative_active')}{draft_info}",
        file=sys.stderr,
    )

    prompt_text = " ".join(args.prompt).strip() if isinstance(args.prompt, list) else (args.prompt or "")
    if prompt_text:
        _stream_daemon_chat(
            daemon_url=daemon_url,
            model=rec.tag,
            messages=[{"role": "user", "content": prompt_text}],
            options=options,
            draft_model=args.draft_model,
            show_telemetry=not args.nowordwrap,
        )
        return 0

    print(
        "Interactive mode (commands: /? /stats /ps /plan /gpu /clear /set temp <v> /bye):",
        file=sys.stderr,
    )
    history: List[Dict[str, str]] = []
    show_stats = True

    while True:
        try:
            user_in = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_in:
            continue

        if user_in in ("/bye", "/exit", "/quit", "exit", "quit"):
            break
        if user_in in ("/?", "/help"):
            print(
                "  /stats          Toggle per-turn speed & speculative acceptance telemetry\n"
                "  /ps             Show loaded models, CPU/GPU split, and VRAM usage\n"
                "  /gpu            Show live GPU utilization, power draw, and temperature\n"
                "  /plan           Show active BetterOllama execution plan\n"
                "  /clear          Clear multi-turn conversation history\n"
                "  /set temp <val> Set sampling temperature (default 0.0 for max speed)\n"
                "  /stop           Unload model from VRAM and exit\n"
                "  /bye            Exit (keeps model warm in background for 5m)"
            )
            continue
        if user_in == "/clear":
            history.clear()
            print("Cleared conversation context.")
            continue
        if user_in == "/stats":
            show_stats = not show_stats
            print(f"Per-turn telemetry {'enabled' if show_stats else 'disabled'}.")
            continue
        if user_in == "/ps":
            _cmd_ps(args)
            continue
        if user_in == "/gpu":
            st = request_json("GET", "/api/betterollama/status", base_url=daemon_url, auto_start=False)
            g = st.get("gpu") or {}
            s = st.get("stats") or {}
            if g:
                print(
                    f"  GPU: {g.get('name')} | VRAM: {g.get('used_bytes',0)//1048576} / "
                    f"{g.get('total_bytes',0)//1048576} MiB | Util: {g.get('gpu_util_pct')}% | "
                    f"Power: {g.get('power_watts')}W | Temp: {g.get('temperature_c')}C\n"
                    f"  Session Avg: {s.get('avg_tokens_per_sec')} tok/s | "
                    f"Draft Acceptance: {s.get('acceptance_rate_pct')}%"
                )
            continue
        if user_in == "/plan":
            _cmd_plan(args)
            continue
        if user_in == "/stop":
            request_json(
                "POST",
                "/api/betterollama/stop",
                payload={"model": rec.tag},
                base_url=daemon_url,
                auto_start=False,
            )
            print(f"Unloaded '{rec.tag}' from VRAM.")
            break
        if user_in.startswith("/set "):
            parts = user_in.split()
            if len(parts) == 3 and parts[1] in ("temp", "temperature"):
                try:
                    options["temperature"] = float(parts[2])
                    print(f"Set temperature = {options['temperature']}")
                except ValueError:
                    print("Invalid float value.")
            else:
                print("Usage: /set temp <float>")
            continue

        history.append({"role": "user", "content": user_in})
        reply = _stream_daemon_chat(
            daemon_url=daemon_url,
            model=rec.tag,
            messages=history,
            options=options,
            draft_model=args.draft_model,
            show_telemetry=show_stats,
        )
        history.append({"role": "assistant", "content": reply})

    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    # Stop BetterOllama daemon if holding VRAM during standalone benchmark
    if is_daemon_running():
        request_json(
            "POST", "/api/betterollama/stop", payload={"model": None}, auto_start=False
        )

    print(f"BetterOllama Benchmark Suite — Target Model: {args.model}")
    print("=" * 84)
    all_results = []

    if not args.skip_stock:
        print("[1/2] Benchmarking Stock Ollama (http://127.0.0.1:11434)...")
        try:
            stock_res = benchmark_stock_ollama(args.model, num_predict=args.num_predict)
            all_results.extend(stock_res)
        except Exception as exc:
            print(f"  Warning: Could not benchmark stock Ollama ({exc})")
        finally:
            release_stock_ollama_vram()

    print("[2/2] Benchmarking BetterOllama Engine...")
    opts = PlanOptions(
        num_ctx=args.ctx,
        kv_cache_type=args.kv_type,
        speculative_mode=args.speculative,
        draft_max=args.draft_max,
    )
    supervisor = EngineSupervisor(default_options=opts)
    try:
        bo_res = benchmark_betterollama(
            supervisor=supervisor,
            model_tag=args.model,
            num_predict=args.num_predict,
            explicit_draft=args.draft_model,
        )
        all_results.extend(bo_res)
    finally:
        supervisor.close()

    print("\n" + "=" * 98)
    print(
        f"{'ENGINE':<28} {'TASK':<36} {'GEN TOK/S':>10} {'PREFILL':>9} {'PEAK GPU':>9} {'PEAK PWR':>9}"
    )
    print("-" * 98)
    for r in all_results:
        short_task = r.task_name[:35]
        print(
            f"{r.engine_name:<28} {short_task:<36} {r.tokens_per_sec:>8.2f}/s "
            f"{r.prompt_tokens_per_sec:>7.1f}/s {r.peak_gpu_util_pct:>7d}% {r.peak_power_watts:>7.1f}W"
        )
    print("=" * 98)
    return 0


def _cmd_build_engine(_args: argparse.Namespace) -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    script = os.path.join(root, "scripts", "build_engine.sh")
    return subprocess.call(["bash", script])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="betterollama",
        description="BetterOllama: Drop-in high-velocity GPU/CPU/NVMe replacement for Ollama.",
    )
    parser.add_argument("-v", "--version", action="version", version=f"betterollama version {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # Core Ollama drop-in commands
    p_pull = sub.add_parser("pull", help="Download a model directly from registry.ollama.ai or hf.co")
    p_pull.add_argument("model", help="Model tag (e.g. qwen2.5-coder:7b or hf.co/org/repo:IQ3_M)")
    p_pull.add_argument(
        "--with-draft",
        action="store_true",
        help="Automatically pull a lightweight matched GPU draft accelerator alongside the model",
    )

    sub.add_parser("list", aliases=["ls", "models"], help="List installed local models")
    sub.add_parser("ps", help="List currently loaded models in VRAM/RAM and live split")

    p_stop = sub.add_parser("stop", help="Unload a running model from GPU VRAM (or stop daemon)")
    p_stop.add_argument("model", nargs="?", default=None, help="Model tag to unload (default: active)")
    p_stop.add_argument("--all", action="store_true", help="Unload all active models")
    p_stop.add_argument("--shutdown", action="store_true", help="Shut down background daemon completely")

    p_rm = sub.add_parser("rm", aliases=["delete"], help="Remove model(s) and garbage-collect unused blobs")
    p_rm.add_argument("models", nargs="+", help="One or more model tags to remove")

    p_cp = sub.add_parser("cp", help="Create a zero-copy tag alias of an existing model")
    p_cp.add_argument("source", help="Source model tag")
    p_cp.add_argument("destination", help="New destination model tag")

    p_show = sub.add_parser("show", help="Show model architecture, quantization, BPW, and metadata")
    p_show.add_argument("model", help="Model tag or GGUF path")

    p_run = sub.add_parser("run", help="Run a model interactively or with a prompt (auto-starts daemon)")
    p_run.add_argument("model", help="Model tag or GGUF path (auto-pulls if missing)")
    p_run.add_argument("prompt", nargs="*", default=None, help="Optional one-shot prompt")
    p_run.add_argument("--draft-model", default=None, help="Explicit draft model override")
    p_run.add_argument("--ctx", type=int, default=4096)
    p_run.add_argument("--kv-type", default="auto", choices=["auto", "q4_0", "q8_0", "f16"])
    p_run.add_argument("--speculative", default="auto", choices=["auto", "draft", "lookup", "off"])
    p_run.add_argument("--tensor-mode", default="auto", choices=["auto", "contiguous", "asymmetric-attn"])
    p_run.add_argument("--draft-max", type=int, default=5)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--num-predict", type=int, default=1024)
    p_run.add_argument("--nowordwrap", action="store_true")

    p_serve = sub.add_parser("serve", help="Run drop-in Ollama + OpenAI HTTP server in foreground")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=11435)
    p_serve.add_argument("--preload", default=None, help="Optional model to preload immediately")
    p_serve.add_argument("--draft-model", default=None)
    p_serve.add_argument("--ctx", type=int, default=4096)
    p_serve.add_argument("--kv-type", default="auto", choices=["auto", "q4_0", "q8_0", "f16"])
    p_serve.add_argument("--speculative", default="auto", choices=["auto", "draft", "lookup", "off"])
    p_serve.add_argument("--tensor-mode", default="auto", choices=["auto", "contiguous", "asymmetric-attn"])
    p_serve.add_argument("--draft-max", type=int, default=5)

    # BetterOllama exclusive power commands
    sub.add_parser("status", help="Inspect GPU NVML telemetry, CPU physical-core mask, and daemon state")

    p_doc = sub.add_parser("doctor", help="Audit system bottlenecks, quantizations, and optimization tips")
    p_doc.add_argument("model", nargs="?", default=None)

    p_plan = sub.add_parser("plan", help="Compute and display optimal heterogeneous execution plan")
    p_plan.add_argument("model", help="Model tag or GGUF path")
    p_plan.add_argument("--draft-model", default=None)
    p_plan.add_argument("--ctx", type=int, default=4096)
    p_plan.add_argument("--kv-type", default="auto", choices=["auto", "q4_0", "q8_0", "f16"])
    p_plan.add_argument("--speculative", default="auto", choices=["auto", "draft", "lookup", "off"])
    p_plan.add_argument("--tensor-mode", default="auto", choices=["auto", "contiguous", "asymmetric-attn"])
    p_plan.add_argument("--draft-max", type=int, default=5)

    p_bench = sub.add_parser("bench", help="Run head-to-head Stock Ollama vs. BetterOllama benchmark")
    p_bench.add_argument("model", nargs="?", default="qwen2.5-coder:14b-instruct-q4_0")
    p_bench.add_argument("--draft-model", default=None)
    p_bench.add_argument("--ctx", type=int, default=4096)
    p_bench.add_argument("--kv-type", default="auto")
    p_bench.add_argument("--speculative", default="auto")
    p_bench.add_argument("--draft-max", type=int, default=5)
    p_bench.add_argument("--num-predict", type=int, default=120)
    p_bench.add_argument("--skip-stock", action="store_true")

    sub.add_parser("build-engine", help="Compile native CUDA SM_XX + SIMD C++ compute backend")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "pull": _cmd_pull,
        "list": _cmd_list,
        "ls": _cmd_list,
        "models": _cmd_list,
        "ps": _cmd_ps,
        "stop": _cmd_stop,
        "rm": _cmd_rm,
        "delete": _cmd_rm,
        "cp": _cmd_cp,
        "show": _cmd_show,
        "run": _cmd_run,
        "serve": _cmd_serve,
        "status": _cmd_status,
        "doctor": _cmd_doctor,
        "plan": _cmd_plan,
        "bench": _cmd_bench,
        "build-engine": _cmd_build_engine,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
