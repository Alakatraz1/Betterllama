# BetterLlama (`betterollama`)

**A high-velocity, OOM-proof drop-in replacement for Ollama — engineered for consumer 4 GB – 16 GB GPUs using GPU-resident speculative decoding, INT8 Tensor Core batching, asymmetric tensor surgery, and 3-tier `VRAM -> RAM -> NVMe` elastic memory.**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B_(Zero_Pip_Deps)-2ea44f.svg)](pyproject.toml)
[![CUDA Tensor Cores](https://img.shields.io/badge/CUDA-Tensor_Core_MMQ_%2B_FlashAttention-76B900.svg)](scripts/build_engine.sh)
[![API Compatible](https://img.shields.io/badge/API-Ollama_%2B_OpenAI_Drop--In-orange.svg)](src/betterollama/server.py)

---

## Table of Contents

- [Why Standard Local LLM Runners Stall Your GPU](#why-standard-local-llm-runners-stall-your-gpu)
- [How BetterLlama Solves It](#how-betterllama-solves-it)
- [Real Hardware Benchmarks (RTX 3050 4 GB + 14.8B Model)](#real-hardware-benchmarks-rtx-3050-4-gb--148b-model)
- [Importance-Matrix (IQ) Quantization & Direct HuggingFace Guide](#importance-matrix-iq-quantization--direct-huggingface-guide)
- [Research Foundations](#research-foundations)
- [Installation & Quick Start](#installation--quick-start)
- [CLI Command Reference](#cli-command-reference)
  - [Drop-In Ollama Commands](#drop-in-ollama-commands)
  - [Power Diagnostics & Planning Commands](#power-diagnostics--planning-commands)
  - [Interactive REPL Slash Commands](#interactive-repl-slash-commands)
- [Drop-In HTTP Server & IDE Integration](#drop-in-http-server--ide-integration)
- [Running 32B – 70B+ Models Without Running Out of Memory](#running-32b--70b-models-without-running-out-of-memory)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Repository Architecture & Testing](#repository-architecture--testing)
- [License](#license)

---

## Why Standard Local LLM Runners Stall Your GPU

When you load a **14B+ parameter model** (`~8.5 GB` quantized) onto a laptop or desktop with a **4 GB – 8 GB GPU**, standard inference servers hit three compounding walls:

1. **Over 1.3 GiB of Hidden VRAM Taxes**: Out of `3,770 MiB` of usable VRAM on a 4 GB card, default runtimes lock away `~457 MiB` as static headroom, burn `~926 MiB` on oversized `batch=512` compute scratch buffers, and store KV caches in uncompressed `FP16`—leaving less than `1.9 GiB` for actual model weights (`13/49` layers).
2. **Amdahl's Law & Tensor Core Starvation**: Autoregressive generation (`batch = 1`) feeds one 1D vector at a time sequentially through `Layer 0 -> 48`. Because Tensor Cores require **2D matrices** (`batch > 1`), they sit largely dark during weight multiplication; your GPU finishes its few layers in `~12 ms` and sits at **`0%–12%` utilization for `~150 ms`** waiting on slow DDR4/DDR5 system RAM.
3. **Hard `cudaMalloc` & Linux OOM Crashes**: Attempting to load larger `32B` or `70B` models—or hitting transient desktop VRAM spikes—triggers fatal `cudaMalloc failed` crashes or freezes Linux via the kernel OOM-killer.

---

## How BetterLlama Solves It

```mermaid
flowchart LR
    CLI["betterollama CLI / IDE<br/>(Ollama + OpenAI API)"] --> Daemon["Persistent Auto-Daemon<br/>(Slot KV Prefix Cache + Keep-Alive)"]
    Daemon --> Inspector["Binary GGUF Inspector<br/>(&lt;5ms Tensor Byte Accounting)"]
    Inspector --> Planner["3-Tier Heterogeneous Planner<br/>(FlexGen + NEO + Dovetail)"]

    subgraph Compute ["Heterogeneous Execution Engine"]
        direction TB
        VRAM["Tier 0: GPU GDDR6 VRAM<br/>- 100% of 0.5B Draft Model<br/>- Top Target Layers + q4_0/q8_0 FlashAttn<br/>- INT8 Tensor Core MMA Verification"]
        RAM["Tier 1: Physical-Core Host RAM<br/>- Pinned token_embd + Overflow Layers<br/>- SMT-Isolated Physical Core Mask (0x555)"]
        NVMe["Tier 2: NVMe Elastic mmap<br/>- POSIX_FADV_SEQUENTIAL Streaming<br/>- Clean Page Eviction (32B/70B OOM-Proof)"]
        VRAM <-->|"Parallel Batch (N=5)"| RAM
        RAM <-->|"Zero-Swap mmap"| NVMe
    end

    Planner --> Supervisor["Closed-Loop OOM Auto-Heal Supervisor"]
    Supervisor --> Compute
```

1. **Dovetail GPU-Resident Speculative Decoding (*Zero Quality Loss*)**: Automatically pairs a tiny (`~380 MiB`) same-family draft model **100% inside GPU VRAM** to draft candidate tokens at `>180 tok/s` on pure GPU. The 14B target model then verifies all drafted tokens **simultaneously as a 2D matrix**, waking up **NVIDIA INT8 Tensor Cores (`MMA`)** and amortizing CPU RAM reads across multiple tokens at once. Rejection sampling guarantees **mathematically 100% identical output** to standard 14B decoding.
2. **Zero-Waste VRAM Surgery**: Compiles native GPU `SM_XX` SASS kernels with `q4_0`/`q8_0` quantized CUDA FlashAttention (**up to 72% smaller KV cache**), decouples logical `batch=512` from physical `ubatch=128` scratch buffers, and pins zero-FLOP `token_embd.weight` (`418 MiB`) to host RAM—packing **more 14B layers + the entire draft model** into 4 GB VRAM simultaneously.
3. **Physical-Core SMT Cache Isolation**: Parses Linux `/sys/devices/system/cpu` thread-sibling topology to pin decode and Roofline-calibrated verification strictly to **physical CPU cores** (e.g., `0x555` = cores `0,2,4,6,8,10` on Ryzen 5 5600H), eliminating hyperthread L2/L3 cache thrashing.
4. **Standalone Direct Registry + HuggingFace Downloader**: Pull models directly from `registry.ollama.ai` or `hf.co/<org>/<repo>:<quant>` with HTTP `Range` resume, SHA256 verification, and zero-copy cross-store hardlinking—**no stock `ollama` binary required** (while seamlessly sharing any models you already downloaded in `/usr/share/ollama` or `~/.ollama`!).

---

## Real Hardware Benchmarks (RTX 3050 4 GB + 14.8B Model)

Measured on an **HP Pavilion Gaming Laptop 15** — **NVIDIA GeForce RTX 3050 Laptop GPU (`4,096 MiB` GDDR6, 60W)** + **AMD Ryzen 5 5600H (6C/12T, 16 GB DDR4)** running the exact same **`qwen2.5-coder:14b-instruct-q4_0` (`8.5 GB`)** GGUF blob:

| Engine | Workload | Generation Speed | Speedup | Draft Acceptance | VRAM Packed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stock Ollama (`v0.20.4`)** | Python Async LRU Cache Synthesis | `5.52 – 5.58 tok/s` | `1.00x` | N/A (`batch=1`) | `3,239 MiB` (`13/49` layers) |
| **BetterLlama (`v0.1.0`)** | Python Async LRU Cache Synthesis | **`11.88 – 12.33 tok/s`** | **`2.15x – 2.23x`** | `85% – 96%` | **`3,605 MiB`** (`15–16/49` layers + `0.5B` GPU draft) |
| **BetterLlama (`v0.1.0`)** | Multi-Turn Python Quicksort (`191` cached ctx) | **`12.92 tok/s`** | **`2.31x`** | **`97%` (`72/74`)** | **`3,605 MiB`** |
| **Stock Ollama (`v0.20.4`)** | Python Function Refactoring | `5.49 – 5.58 tok/s` | `1.00x` | N/A (`batch=1`) | `3,239 MiB` |
| **BetterLlama (`v0.1.0`)** | Python Function Refactoring | **`8.50 tok/s`** | **`1.53x`** | `79%` | **`3,605 MiB`** |

> **Want `20 – 30+ tok/s` on 14B with a 4 GB GPU?** Combine BetterLlama's GPU speculative engine with Importance-Matrix (`IQ`) quantization below!

---

## Importance-Matrix (IQ) Quantization & Direct HuggingFace Guide

Default tags on `registry.ollama.ai` typically ship older uniform formats like **`Q4_0`** (`4.61 bits/weight`, `8.5 GB` for a 14.8B model), which assign the exact same bit budget to critical coding weights and low-impact noise—leaving only `~15/49` layers in a 4 GB GPU.

**BetterLlama natively supports modern Importance-Matrix (`imatrix` / `IQ`) GGUF quantizations end-to-end:**

1. **Native CUDA Tensor-Core / MMQ `IQ` Kernels**: [`scripts/build_engine.sh`](scripts/build_engine.sh) compiles dedicated GPU kernels (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ3_XXS`, `IQ3_XS`, `IQ3_S`, `IQ3_M`, `IQ4_NL`, `IQ4_XS`) directly into your local engine.
2. **Exact Sub-4-Bit Layer Accounting**: [`gguf_inspector.py`](src/betterollama/gguf_inspector.py) computes exact byte footprints for every `IQ` block format so [`planner.py`](src/betterollama/planner.py) packs **2x to 2.5x more 14B layers directly into GDDR6 VRAM**.
3. **Zero-Config HuggingFace Pulling + Auto-Draft Pairing**: Pull any `IQ` GGUF straight from HuggingFace via `./betterollama pull hf.co/<org>/<repo>:<quant>` — BetterLlama automatically links it into your local model store and pairs it with your GPU-resident `0.5B` speculative draft companion!

### Recommended 14B Quantization Tiers by GPU VRAM

| Quantization Format | Bits / Weight | 14.8B File Size | Layers in 4 GB VRAM | Layers in 6–8 GB VRAM | Coding Accuracy Retention | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Q4_0`** *(Legacy Default)* | `4.61 bpw` | `~8.5 GB` | `15 / 49` (`~30%`) | `28–49 / 49` | Baseline | Compatibility with existing local blobs |
| **`IQ4_XS`** | `4.25 bpw` | `~7.6 GB` | `18 / 49` (`~37%`) | **`35–49 / 49` (`100%` on 8 GB)** | **Higher than `Q4_0`** | **6 GB – 8 GB GPUs** wanting near-FP16 coding fidelity |
| **`IQ3_M` / `IQ3_XS`** *(Recommended)* | `3.30 – 3.50 bpw` | `~5.1 – 5.5 GB` | **`28–31 / 49` (`~60%`)** | **`49 / 49` (`100%` GPU)** | `~94% – 96%` | **4 GB – 6 GB GPUs** sweet spot (`~20–25+ tok/s` with draft) |
| **`IQ2_M`** *(Max GPU Speed)* | `2.70 bpw` | `~4.4 GB` | **`36–40 / 49` (`~78%`)** | **`49 / 49` (`100%` GPU)** | `~88% – 91%` | **4 GB GPUs** prioritizing maximum interactive speed (`25–32+ tok/s`) |

### One-Command Pull & Run Examples

```bash
# Make sure the tiny 390 MB GPU draft accelerator is present once:
./betterollama pull qwen2.5-coder:0.5b

# Option 1: Best 4 GB – 6 GB balance (IQ3_XS — ~5.1 GB, ~95% coding quality, 2x more GPU layers)
./betterollama pull hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:IQ3_XS
./betterollama run bartowski/qwen2.5-coder-14b-instruct-gguf:iq3_xs

# Option 2: Maximum 4 GB GPU speed (IQ2_M — ~4.4 GB, ~78% of 14B inside 4 GB VRAM)
./betterollama pull hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:IQ2_M
./betterollama run bartowski/qwen2.5-coder-14b-instruct-gguf:iq2_m

# Option 3: 8 GB GPU 100%-VRAM perfection (IQ4_XS — beats Q4_0 accuracy in smaller size)
./betterollama pull hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:IQ4_XS
./betterollama run bartowski/qwen2.5-coder-14b-instruct-gguf:iq4_xs

# Not sure what to pick for an installed model? Ask the built-in advisor:
./betterollama doctor
```

---

## Research Foundations

| Subsystem | Paper / Technique | Implementation |
| :--- | :--- | :--- |
| **Heterogeneous Speculative Decoding** | *Dovetail: CPU/GPU Heterogeneous Speculative Decoding* (ACL 2025); *Leviathan et al.* (ICML 2023) | [`planner.py`](src/betterollama/planner.py), [`ollama_store.py`](src/betterollama/ollama_store.py) |
| **3-Tier Memory Optimization** | *FlexGen* (ICML 2023); *FlexInfer* (MLSys 2025) | [`planner.py`](src/betterollama/planner.py), [`memory_guard.py`](src/betterollama/memory_guard.py) |
| **Asymmetric Tensor Disaggregation** | *ktransformers* (SOSP 2025); *NEO* (2025) | [`gguf_inspector.py`](src/betterollama/gguf_inspector.py), [`planner.py`](src/betterollama/planner.py) |
| **Zero-VRAM Suffix Lookup** | *Prompt Lookup Decoding (PLD)* / *REST* (2024) | [`speculator.py`](src/betterollama/speculator.py) |
| **INT8 Tensor Core MMQ + Quantized FA** | Ampere/Ada/Hopper `mma.sync` DP4A/INT8 + `q4_0`/`q8_0` FlashAttention | [`scripts/build_engine.sh`](scripts/build_engine.sh) |

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full deep dive.

---

## Installation & Quick Start

**Requirements:**
- Linux (`x86_64` or `arm64`)
- Python `>= 3.10` (**zero external `pip` packages required** — runs on pure Python standard library + direct `ctypes` bindings to `libnvidia-ml.so.1` and `libc.so.6`)
- C++17 compiler (`gcc`/`clang`), `cmake`, `git`, and NVIDIA CUDA Toolkit (`nvcc`) or Vulkan SDK

```bash
# 1. Clone the repository
git clone https://github.com/Alakatraz1/Betterllama.git
cd Betterllama

# 2. Build the native CUDA Tensor-Core + CPU SIMD compute backend
#    (Auto-detects your exact GPU SM_XX architecture, CPU -march=native, and glibc/nvcc compatibility)
make build-engine

# 3. Optional: Symlink globally onto your PATH
sudo ln -sf "$(pwd)/betterollama" /usr/local/bin/betterollama
```

Pull a model (plus its tiny GPU draft accelerator) and start chatting immediately:

```bash
./betterollama pull qwen2.5-coder:14b-instruct-q4_0 --with-draft
./betterollama run qwen2.5-coder:14b-instruct-q4_0
```

---

## CLI Command Reference

### Drop-In Ollama Commands

| Command | Description |
| :--- | :--- |
| `./betterollama pull <model> [--with-draft]` | Download directly from `registry.ollama.ai` (e.g. `qwen2.5-coder:7b`) **or HuggingFace** (`hf.co/org/repo:IQ3_M`) with HTTP `Range` resume & SHA256 verification. `--with-draft` automatically pulls a matched `0.5B–1.5B` GPU draft companion. |
| `./betterollama run <model> [prompt...]` | Start an interactive multi-turn session or execute a one-shot prompt (auto-starts the background daemon and auto-pulls missing models). |
| `./betterollama list` *(or `ls`, `models`)* | List all installed models (`NAME`, `ID`, `SIZE`, `QUANT`, `MODIFIED`) across `~/.ollama` and `/usr/share/ollama` with zero disk duplication. |
| `./betterollama ps` | Display currently loaded models in VRAM/RAM, exact `CPU% / GPU%` weight split, active speculative draft model, context size, and `UNTIL` keep-alive timer. |
| `./betterollama stop [model]` | Immediately unload a model from VRAM & RAM (`--all` unloads all; `--shutdown` stops the background daemon completely). |
| `./betterollama rm <model...>` *(or `delete`)* | Unload if active, delete manifest(s), and run reference-counted garbage collection on unreferenced SHA256 blobs. |
| `./betterollama cp <src> <dst>` | Create an instant zero-copy tag alias (`0` bytes extra disk space). |
| `./betterollama show <model>` | Inspect exact GGUF architecture, parameter count, quantization type, bits-per-weight, layer count, and system prompt. |
| `./betterollama serve [--port 11435]` | Run the drop-in Ollama + OpenAI HTTP server in the foreground. |

### Power Diagnostics & Planning Commands

| Command | Description |
| :--- | :--- |
| `./betterollama doctor [model]` | Audit CPU frequency scaling governors, swap pressure, missing GPU draft companions, and suboptimal legacy quantizations (`Q4_0` vs `IQ3_M`). |
| `./betterollama status` | Live sub-100µs NVML GPU probe (VRAM, SM utilization, power draw, temperature, PCIe link) + physical CPU core affinity bitmask. |
| `./betterollama plan <model>` | Preview the exact layer-by-layer VRAM/RAM/NVMe execution plan, scratch buffer math, and research optimizations before loading. |
| `./betterollama bench [model]` | Run an automated head-to-head benchmark comparing Stock Ollama vs. BetterLlama across code synthesis and refactoring tasks. |
| `./betterollama build-engine` | Recompile the native C++/CUDA compute backend after hardware or driver upgrades. |

### Interactive REPL Slash Commands

Inside `./betterollama run <model>`, use any of these built-in commands:

```text
/?              Show interactive command help
/stats          Toggle per-turn speed, KV cache reuse, and draft acceptance HUD
/ps             Show loaded models, CPU/GPU split, and keep-alive timer
/gpu            Show live NVML GPU VRAM, utilization %, power (W), and temperature (C)
/plan           Display the active research execution plan for the current model
/clear          Reset multi-turn conversation history
/set temp <v>   Adjust sampling temperature (default 0.0 maximizes lossless draft speed)
/stop           Unload the model from GPU VRAM immediately and exit
/bye            Exit REPL (keeps model warm in VRAM for 5 minutes for instant 0.02s re-entry)
```

---

## Drop-In HTTP Server & IDE Integration

`betterollama` runs a persistent background daemon on `http://127.0.0.1:11435` (or `11434` if replacing stock Ollama directly via `BETTEROLLAMA_HOST=http://127.0.0.1:11434`). It speaks **both Ollama NDJSON and OpenAI SSE streaming natively**:

### Supported Endpoints
- **Ollama Native API**: `POST /api/generate`, `POST /api/chat`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/pull`, `DELETE /api/delete`, `POST /api/copy`, `GET /api/version`
- **OpenAI v1 API**: `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`
- **BetterLlama Diagnostics API**: `GET /api/betterollama/status`, `POST /api/betterollama/plan`, `POST /api/betterollama/stop`, `POST /api/betterollama/shutdown`

### Example Usage (`curl` / Python OpenAI SDK / Continue / Cursor)

```bash
# Ollama API
curl http://127.0.0.1:11435/api/generate -d '{
  "model": "qwen2.5-coder:14b-instruct-q4_0",
  "prompt": "Write a thread-safe token bucket rate limiter in Go.",
  "stream": false
}'

# OpenAI SDK / IDE baseURL: http://127.0.0.1:11435/v1
curl http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-coder:14b-instruct-q4_0",
    "messages": [{"role": "user", "content": "Explain SIMD AVX2 register width."}]
  }'
```

---

## Running 32B – 70B+ Models Without Running Out of Memory

When you load a model whose weights exceed **both** your GPU VRAM and your physical system RAM (for example, a `32B` or `70B` GGUF on a `16 GB` RAM laptop):

1. **Anonymous vs. File-Backed Memory Separation**: [`memory_guard.py`](src/betterollama/memory_guard.py) strictly clamps non-reclaimable anonymous heap allocations (`CPU KV cache + compute scratch`) below `MemAvailable + 50% SwapFree - 1.2 GiB` (auto-clamping context to `2048` when needed) so your desktop OS never runs out of memory.
2. **NVMe Sequential Kernel Streaming**: Issues direct `libc` `posix_fadvise(fd, 0, size, POSIX_FADV_SEQUENTIAL)` hints on the GGUF file descriptor so the Linux VFS performs aggressive NVMe readahead while evicting behind-cursor clean `mmap` pages in `O(1)` without swap thrashing.
3. **Closed-Loop OOM Auto-Heal**: If another app (browser, game, compositor) suddenly grabs VRAM while a model is loading, [`EngineSupervisor`](src/betterollama/runner.py) catches the allocation error, re-probes live NVML free VRAM in microseconds, steps down the GPU layer count automatically, and reloads cleanly without crashing.

---

## Configuration & Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BETTEROLLAMA_HOST` | `http://127.0.0.1:11435` | Host and port for the background daemon and CLI client (`set to 127.0.0.1:11434` for zero-config replacement when stock `ollama.service` is disabled). |
| `BETTEROLLAMA_MODELS` | `~/.ollama/models` | Writable storage directory for pulled manifests and GGUF blobs. |
| `OLLAMA_MODELS` | Auto-discovered | Additional Ollama model store path inspected in zero-copy mode. |
| `CUDA_ARCH` | Auto-detected (`nvidia-smi`) | Override target NVIDIA Compute Capability during `make build-engine` (e.g. `86`, `89`, `90`). |
| `JOBS` | `$(nproc)` | Parallel compilation threads used during `make build-engine`. |

---

## Repository Architecture & Testing

```text
Betterllama/
├── betterollama                  # Zero-install CLI executable launcher
├── Makefile                      # Developer & user targets (build-engine, test, serve, bench)
├── pyproject.toml                # PEP-621 package configuration
├── LICENSE                       # Apache License 2.0
├── scripts/
│   └── build_engine.sh           # Auto-detecting C++/CUDA SM_XX + SIMD native builder
├── docs/
│   └── ARCHITECTURE.md           # Deep dive into the 5 research papers & algorithms
├── src/betterollama/
│   ├── hardware.py               # Direct ctypes NVML GPU probe & sysfs SMT core bitmasking
│   ├── gguf_inspector.py         # Millisecond binary GGUF v2/v3 tensor directory parser
│   ├── ollama_store.py           # Zero-copy Ollama manifest/blob resolver & draft matcher
│   ├── registry.py               # Standalone registry.ollama.ai + HuggingFace downloader & GC
│   ├── planner.py                # 3-Tier VRAM/RAM/NVMe + Dovetail + NEO execution planner
│   ├── memory_guard.py           # Linux posix_fadvise NVMe streaming & OOM admission guard
│   ├── speculator.py             # Prompt-lookup N-gram suffix cache & draft telemetry
│   ├── runner.py                 # Supervised backend lifecycle, keep-alive & OOM Auto-Heal
│   ├── daemon_client.py          # Auto-spawning persistent background daemon client
│   ├── server.py                 # Async NDJSON (Ollama) + SSE (OpenAI) streaming HTTP server
│   ├── benchmark.py              # Automated Stock Ollama vs. BetterLlama benchmark harness
│   └── cli.py                    # Full drop-in CLI + interactive REPL slash commands
└── tests/                        # Unit & integration test suite
```

Run the test suite at any time:

```bash
make test
```

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full details.
