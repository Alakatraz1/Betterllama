"""Automated Head-to-Head Benchmark Harness (Stock Ollama vs. BetterOllama).

Measures cold/warm token generation throughput (`tok/s`), prompt prefill throughput,
peak & average NVIDIA GPU SM utilization (`%`), GPU power draw (`W`), and VRAM
packing efficiency across general coding & refactoring tasks.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional

from betterollama.hardware import probe_gpus
from betterollama.runner import EngineSupervisor


@dataclass
class BenchmarkRunResult:
    engine_name: str
    task_name: str
    tokens_generated: int
    eval_seconds: float
    tokens_per_sec: float
    prompt_tokens_per_sec: float
    peak_gpu_util_pct: int
    avg_gpu_util_pct: float
    peak_power_watts: float
    peak_vram_mib: float
    draft_acceptance_pct: float = 0.0


class _GPUTelemetrySampler:
    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.utils: List[int] = []
        self.powers: List[float] = []
        self.vrams: List[float] = []

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            gpus = probe_gpus()
            if gpus:
                g = gpus[0]
                self.utils.append(g.gpu_util_pct)
                self.powers.append(g.power_watts)
                self.vrams.append(g.used_mib)
            time.sleep(self.interval_sec)

    @property
    def peak_util(self) -> int:
        return max(self.utils) if self.utils else 0

    @property
    def avg_util(self) -> float:
        active = [u for u in self.utils if u > 0]
        if not active:
            return 0.0
        return round(sum(active) / len(active), 1)

    @property
    def peak_power(self) -> float:
        return round(max(self.powers), 1) if self.powers else 0.0

    @property
    def peak_vram(self) -> float:
        return round(max(self.vrams), 1) if self.vrams else 0.0


DEFAULT_CODING_TASKS: List[Dict[str, str]] = [
    {
        "name": "Code Synthesis (Python Async LRU Cache)",
        "prompt": (
            "Write a clean Python class `AsyncLRUCache` using `collections.OrderedDict` and "
            "`asyncio.Lock` with `get(key)` and `put(key, value)` methods and type annotations. "
            "Output code only."
        ),
    },
    {
        "name": "Code Refactoring (Speculative Suffix + Draft Heavy)",
        "prompt": (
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
            "    return packed_layers, consumed\n\n"
            "Output only the refactored Python function."
        ),
    },
]


def benchmark_stock_ollama(
    model_tag: str,
    num_predict: int = 120,
    ollama_url: str = "http://127.0.0.1:11434",
) -> List[BenchmarkRunResult]:
    results: List[BenchmarkRunResult] = []
    # Warmup / ensure loaded
    warm = json.dumps(
        {
            "model": model_tag,
            "prompt": "Hi",
            "stream": False,
            "options": {"num_predict": 2, "temperature": 0},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=warm,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as _:
        pass

    for task in DEFAULT_CODING_TASKS:
        sampler = _GPUTelemetrySampler()
        sampler.start()
        body = json.dumps(
            {
                "model": model_tag,
                "prompt": task["prompt"],
                "stream": False,
                "options": {"num_predict": num_predict, "temperature": 0},
            }
        ).encode("utf-8")
        greq = urllib.request.Request(
            f"{ollama_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(greq, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        sampler.stop()

        eval_cnt = int(data.get("eval_count", 0))
        eval_s = max(0.001, float(data.get("eval_duration", 1)) / 1e9)
        peval_cnt = int(data.get("prompt_eval_count", 0))
        peval_s = max(0.001, float(data.get("prompt_eval_duration", 1)) / 1e9)

        results.append(
            BenchmarkRunResult(
                engine_name="Stock Ollama",
                task_name=task["name"],
                tokens_generated=eval_cnt,
                eval_seconds=round(eval_s, 2),
                tokens_per_sec=round(eval_cnt / eval_s, 2),
                prompt_tokens_per_sec=round(peval_cnt / peval_s, 2),
                peak_gpu_util_pct=sampler.peak_util,
                avg_gpu_util_pct=sampler.avg_util,
                peak_power_watts=sampler.peak_power,
                peak_vram_mib=sampler.peak_vram,
            )
        )
    return results


def benchmark_betterollama(
    supervisor: EngineSupervisor,
    model_tag: str,
    num_predict: int = 120,
    explicit_draft: Optional[str] = None,
) -> List[BenchmarkRunResult]:
    plan = supervisor.ensure_loaded(model_tag, explicit_draft=explicit_draft)
    results: List[BenchmarkRunResult] = []

    for task in DEFAULT_CODING_TASKS:
        sampler = _GPUTelemetrySampler()
        sampler.start()
        body = json.dumps(
            {
                "messages": [{"role": "user", "content": task["prompt"]}],
                "max_tokens": num_predict,
                "temperature": 0.0,
                "stream": False,
                "cache_prompt": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{supervisor.backend_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_s = max(0.001, time.perf_counter() - t0)
        sampler.stop()

        timings = data.get("timings") or {}
        usage = data.get("usage") or {}
        pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        pred_s = float(timings.get("predicted_ms", wall_s * 1000.0)) / 1000.0
        prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
        prompt_s = max(0.001, float(timings.get("prompt_ms", 1.0)) / 1000.0)
        draft_n = int(timings.get("draft_n", 0))
        draft_acc = int(timings.get("draft_n_accepted", 0))
        acc_pct = round((draft_acc / draft_n) * 100.0, 1) if draft_n > 0 else 0.0

        results.append(
            BenchmarkRunResult(
                engine_name=f"BetterOllama ({plan.speculative_active})",
                task_name=task["name"],
                tokens_generated=pred_n,
                eval_seconds=round(pred_s, 2),
                tokens_per_sec=round(pred_n / max(0.001, pred_s), 2),
                prompt_tokens_per_sec=round(prompt_n / prompt_s, 2),
                peak_gpu_util_pct=sampler.peak_util,
                avg_gpu_util_pct=sampler.avg_util,
                peak_power_watts=sampler.peak_power,
                peak_vram_mib=sampler.peak_vram,
                draft_acceptance_pct=acc_pct,
            )
        )
    return results
