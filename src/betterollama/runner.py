"""Supervised C++/CUDA Engine Manager with Keep-Alive & Closed-Loop OOM Auto-Heal.

Manages the lifecycle of the native `llama-server` backend process:
- Automatically evicts idle models held in stock Ollama (`keep_alive: 0`) so
  BetterOllama claims 100% of physical GPU VRAM.
- Tracks Ollama-style idle `keep_alive` TTL (default 5 minutes) with automatic
  background VRAM unloading when idle.
- Applies Linux `posix_fadvise` kernel readahead/eviction policies on GGUF files.
- Implements Closed-Loop OOM Auto-Heal: if external desktop VRAM spikes cause
  `cudaMalloc` failure during load, automatically re-probes NVML free VRAM,
  increments `backoff_step`, recomputes the optimal plan, and reloads seamlessly.
"""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any, Deque, Dict, List, Optional

from betterollama.gguf_inspector import GGUFModelProfile, inspect_gguf
from betterollama.hardware import capture_system_snapshot
from betterollama.memory_guard import apply_gguf_fadvise
from betterollama.ollama_store import (
    LocalModelRecord,
    find_compatible_draft_model,
    resolve_model,
)
from betterollama.planner import ExecutionPlan, PlanOptions, build_execution_plan
from betterollama.speculator import PromptLookupCache, SpeculativeStats


def parse_keep_alive(val: Any, default_sec: float = 300.0) -> float:
    """Parse Ollama keep_alive values (`0`, `-1`, `'5m'`, `'300s'`, `'1h'`, int seconds)."""
    if val is None:
        return default_sec
    if isinstance(val, (int, float)):
        if val < 0:
            return 86400.0 * 365
        return float(val)
    s = str(val).strip().lower()
    if not s:
        return default_sec
    if s in ("-1", "forever", "inf"):
        return 86400.0 * 365
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([smhd]?)$", s)
    if not m:
        return default_sec
    num = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
    return num * mult


def find_engine_binary(binary_name: str = "llama-server") -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.path.join(root, "bin", binary_name),
        os.path.join(root, "vendor", "llama.cpp", "build", "bin", binary_name),
        shutil.which(binary_name) or "",
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        f"Native engine binary '{binary_name}' not found. "
        "Run `./betterollama build-engine` or `make build-engine` first."
    )


def release_stock_ollama_vram(ollama_url: str = "http://127.0.0.1:11434") -> List[str]:
    """Politely ask stock `ollama.service` to unload idle VRAM-resident runners (`keep_alive: 0`)."""
    evicted: List[str] = []
    try:
        req = urllib.request.Request(f"{ollama_url}/api/ps", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for model in data.get("models", []):
            name = model.get("name") or model.get("model")
            if not name:
                continue
            payload = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
            unload_req = urllib.request.Request(
                f"{ollama_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(unload_req, timeout=4.0) as _:
                pass
            evicted.append(name)
        if evicted:
            time.sleep(0.6)
    except Exception:
        pass
    return evicted


def _pick_free_port(preferred: int = 11436) -> int:
    with socket.socket(socket.AF_INET, socket.SO_STREAM if hasattr(socket, "SO_STREAM") else socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


class EngineSupervisor:
    """Thread-safe supervisor managing active model execution, keep-alive, and auto-heal."""

    def __init__(
        self,
        default_options: Optional[PlanOptions] = None,
        backend_port: int = 11436,
        default_keep_alive_sec: float = 300.0,
    ) -> None:
        self._lock = threading.RLock()
        self.default_options = default_options or PlanOptions()
        self._preferred_port = backend_port
        self.backend_port: int = backend_port
        self.default_keep_alive_sec = default_keep_alive_sec
        self._proc: Optional[subprocess.Popen[str]] = None
        self._log_ring: Deque[str] = collections.deque(maxlen=250)
        self.active_record: Optional[LocalModelRecord] = None
        self.active_profile: Optional[GGUFModelProfile] = None
        self.active_plan: Optional[ExecutionPlan] = None
        self.loaded_at: float = 0.0
        self.expires_at: float = 0.0
        self._active_requests: int = 0
        self.stats = SpeculativeStats()
        self.lookup_cache = PromptLookupCache()
        self._unsupported_flags: set[str] = set()
        self._closed = False
        self._reaper = threading.Thread(target=self._idle_reaper_loop, daemon=True)
        self._reaper.start()

    @property
    def backend_url(self) -> str:
        return f"http://127.0.0.1:{self.backend_port}"

    def touch(self, keep_alive: Any = None) -> None:
        ttl = parse_keep_alive(keep_alive, self.default_keep_alive_sec)
        with self._lock:
            if ttl <= 0:
                self.stop()
            else:
                self.expires_at = time.time() + ttl

    def begin_request(self) -> None:
        with self._lock:
            self._active_requests += 1
            self.expires_at = max(self.expires_at, time.time() + self.default_keep_alive_sec)

    def end_request(self, keep_alive: Any = None) -> None:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            self.touch(keep_alive)

    def expires_in_seconds(self) -> float:
        if not self.active_plan or self.expires_at <= 0:
            return 0.0
        return max(0.0, self.expires_at - time.time())

    def _idle_reaper_loop(self) -> None:
        while not self._closed:
            time.sleep(2.0)
            with self._lock:
                if (
                    self.active_plan is not None
                    and self._active_requests == 0
                    and self.expires_at > 0
                    and time.time() >= self.expires_at
                ):
                    self.stop()

    def is_healthy(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            return False
        try:
            req = urllib.request.Request(f"{self.backend_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stop(self, target_model: Optional[str] = None) -> bool:
        """Stop active runner (optionally matching `target_model`). Returns True if unloaded."""
        with self._lock:
            if self._proc is None and self.active_record is None:
                return False
            if target_model and self.active_record is not None:
                try:
                    resolved = resolve_model(target_model)
                    if resolved.gguf_path != self.active_record.gguf_path and target_model != self.active_record.tag:
                        return False
                except FileNotFoundError:
                    if target_model != self.active_record.tag:
                        return False

            if self._proc is not None:
                proc = self._proc
                self._proc = None
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
            self.active_plan = None
            self.active_record = None
            self.active_profile = None
            self.expires_at = 0.0
            return True

    def close(self) -> None:
        self._closed = True
        self.stop()

    def ensure_loaded(
        self,
        model_identifier: str,
        override_options: Optional[PlanOptions] = None,
        explicit_draft: Optional[str] = None,
        keep_alive: Any = None,
    ) -> ExecutionPlan:
        with self._lock:
            record = resolve_model(model_identifier)
            if (
                self.active_record is not None
                and self.active_record.gguf_path == record.gguf_path
                and self.active_plan is not None
                and override_options is None
                and self.is_healthy()
            ):
                self.touch(keep_alive)
                return self.active_plan

            self.stop()
            release_stock_ollama_vram()

            target_prof = inspect_gguf(record.gguf_path)
            opts = override_options or PlanOptions(
                num_ctx=self.default_options.num_ctx,
                kv_cache_type=self.default_options.kv_cache_type,
                speculative_mode=self.default_options.speculative_mode,
                tensor_mode=self.default_options.tensor_mode,
                draft_max=self.default_options.draft_max,
                draft_min=self.default_options.draft_min,
                draft_p_min=self.default_options.draft_p_min,
            )

            draft_rec: Optional[LocalModelRecord] = None
            draft_prof: Optional[GGUFModelProfile] = None
            if opts.speculative_mode in ("auto", "draft"):
                if explicit_draft:
                    draft_rec = resolve_model(explicit_draft)
                    draft_prof = inspect_gguf(draft_rec.gguf_path)
                else:
                    draft_rec = find_compatible_draft_model(
                        target=record,
                        target_arch=target_prof.architecture,
                        target_vocab_size=target_prof.vocab_size,
                    )
                    if draft_rec is not None:
                        draft_prof = inspect_gguf(draft_rec.gguf_path)

            server_bin = find_engine_binary("llama-server")
            last_error = ""

            for attempt in range(5):
                opts.backoff_step = attempt
                snapshot = capture_system_snapshot(storage_path=os.path.dirname(record.gguf_path))
                plan = build_execution_plan(
                    target_tag=record.tag,
                    target_profile=target_prof,
                    system=snapshot,
                    options=opts,
                    draft_tag=draft_rec.tag if draft_rec else None,
                    draft_profile=draft_prof,
                )

                apply_gguf_fadvise(record.gguf_path, plan.fadvise_policy)
                if plan.draft_gguf:
                    apply_gguf_fadvise(plan.draft_gguf, "ram-resident")

                self.backend_port = _pick_free_port(self._preferred_port)
                cmd = plan.to_llama_server_args(
                    server_bin=server_bin,
                    host="127.0.0.1",
                    port=self.backend_port,
                )
                cmd = self._filter_unsupported_flags(cmd)

                self._log_ring.clear()
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                self._proc = proc
                reader = threading.Thread(
                    target=self._drain_logs, args=(proc,), daemon=True
                )
                reader.start()

                ok, err_reason = self._wait_until_ready(proc, timeout_sec=95.0)
                if ok:
                    self.active_record = record
                    self.active_profile = target_prof
                    self.active_plan = plan
                    self.loaded_at = time.time()
                    self.touch(keep_alive)
                    return plan

                last_error = err_reason
                self.stop()

                joined_logs = "\n".join(self._log_ring)
                if self._detect_unsupported_cli_flag(joined_logs):
                    continue

            raise RuntimeError(
                f"Failed to start BetterOllama engine after auto-heal retries: {last_error}\n"
                f"Recent engine logs:\n" + "\n".join(list(self._log_ring)[-25:])
            )

    def _filter_unsupported_flags(self, cmd: List[str]) -> List[str]:
        if not self._unsupported_flags:
            return cmd
        filtered: List[str] = []
        skip_next = False
        for idx, token in enumerate(cmd):
            if skip_next:
                skip_next = False
                continue
            if token in self._unsupported_flags:
                if idx + 1 < len(cmd) and not cmd[idx + 1].startswith("--"):
                    skip_next = True
                continue
            filtered.append(token)
        return filtered

    def _detect_unsupported_cli_flag(self, log_text: str) -> bool:
        for line in log_text.splitlines():
            if "invalid argument:" in line or "unknown argument:" in line or "unrecognized option" in line:
                for token in line.split():
                    cleaned = token.strip("'\"`,:")
                    if cleaned.startswith("--") and cleaned not in ("--model", "--port"):
                        self._unsupported_flags.add(cleaned)
                        return True
        return False

    def _drain_logs(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._log_ring.append(line.rstrip("\n"))
        except Exception:
            pass

    def _wait_until_ready(
        self, proc: subprocess.Popen[str], timeout_sec: float = 90.0
    ) -> tuple[bool, str]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                return False, f"Engine process exited early with status {rc}"
            try:
                req = urllib.request.Request(f"{self.backend_url}/health", method="GET")
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read().decode("utf-8"))
                        if body.get("status") == "ok":
                            return True, ""
            except urllib.error.HTTPError as he:
                if he.code != 503:
                    pass
            except Exception:
                pass
            time.sleep(0.25)
        return False, "Timed out waiting for engine readiness"

    def recent_logs(self, limit: int = 40) -> List[str]:
        return list(self._log_ring)[-limit:]

    def status_dict(self) -> Dict[str, Any]:
        snap = capture_system_snapshot()
        gpu = snap.primary_gpu
        return {
            "healthy": self.is_healthy(),
            "active_model": self.active_record.tag if self.active_record else None,
            "backend_url": self.backend_url if self.active_plan else None,
            "uptime_seconds": round(time.time() - self.loaded_at, 1) if self.loaded_at else 0.0,
            "expires_in_seconds": round(self.expires_in_seconds(), 1),
            "plan": asdict(self.active_plan) if self.active_plan else None,
            "stats": {
                "total_requests": self.stats.total_requests,
                "total_tokens_generated": self.stats.total_tokens_generated,
                "avg_tokens_per_sec": round(self.stats.avg_tokens_per_sec, 2),
                "drafted_tokens": self.stats.drafted_tokens,
                "accepted_tokens": self.stats.accepted_tokens,
                "acceptance_rate_pct": round(self.stats.acceptance_rate_pct, 1),
            },
            "gpu": asdict(gpu) if gpu else None,
        }
