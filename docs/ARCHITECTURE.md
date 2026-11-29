# BetterOllama Architecture & Research Foundations

BetterOllama is designed from first principles to break the **Single-Token Memory-Bandwidth Bottleneck** and **Static Allocation OOM Wall** on consumer hardware (such as 4 GB – 8 GB laptop GPUs paired with 16 GB – 32 GB system RAM).

## 1. Why Standard Hybrid Inference Stalls the GPU

When a model exceeds physical GPU VRAM (for example, a `14.8B` model requiring `8.5 GB` of weights on a `4.0 GB` RTX 3050 Laptop GPU):

1. **Hidden Non-Weight VRAM Taxes**: Standard runtimes reserve `~450+ MiB` as static headroom, allocate `~925 MiB` for `batch=512` CUDA compute scratch buffers, and store KV caches in uncompressed `FP16` (`~768 MiB` at 4k context). Out of `3,770 MiB` usable VRAM, less than `1.9 GiB` remains for weights (`13/49` layers).
2. **Amdahl's Law Pipeline Starvation**: Autoregressive decoding (`batch = 1`) executes strictly layer-by-layer (`Layer 0 -> 48`). The CPU spends `~153 ms` streaming `6+ GiB` of weights over a `~42 GB/s` DDR4 bus, while the GPU finishes its `1.9 GiB` slice on `192 GB/s` GDDR6 in `~12 ms` and sits **completely idle (`0% SM utilization`) for 92% of every token cycle**.
3. **Hard Allocation Crashes**: Loading 32B or 70B models—or experiencing transient desktop VRAM spikes—triggers fatal `cudaMalloc` aborts or freezes Linux via the kernel OOM-killer.

---

## 2. Five Research Pillars Implemented in BetterOllama

### Pillar I: Heterogeneous Speculative Decoding (*Dovetail*, ACL 2025; *Leviathan et al.*, ICML 2023)
While single-token decoding (`batch = 1`) on CPU+GPU hybrid memory runs at `~6 tok/s`, batched forward evaluation (`batch = 6..8`) runs at `>50 tok/s` because weight matrices are fetched from DDR4 RAM **once** and amortized across all candidate tokens simultaneously via AVX2 FMA + CUDA INT8 DP4A MMQ kernels.

`BetterOllama` automatically discovers or pairs a small, tokenizer-compatible draft model (e.g. `Qwen2.5-Coder-0.5B`, `~380 MiB`) and locks **100% of the draft model inside GDDR6 VRAM** alongside a calibrated target layer budget:
- **Drafting Phase (100% GPU)**: Executes purely inside VRAM at `>180 tok/s` with zero CPU RAM bottleneck.
- **Verification Phase (Parallel Batch)**: Verifies `draft_max = 6` candidate tokens in one batched pass using exact speculative rejection sampling—producing **mathematically lossless 14B output** at a fraction of the memory bandwidth cost.
- **Zero-VRAM Suffix / N-Gram Lookup (*Prompt Lookup Decoding*)**: Simultaneously indexes prompt & conversation code tokens so repetitive boilerplate, refactoring, and structured outputs match multi-token spans in `O(1)` host lookup.

### Pillar II: Zero-Waste Scratch & Quantized KV Cache (*FlexGen*, ICML 2023; *FlexInfer*, MLSys 2025)
Before loading a single weight byte, [`gguf_inspector.py`](../src/betterollama/gguf_inspector.py) parses the binary GGUF v2/v3 tensor directory in `<5 ms` and [`planner.py`](../src/betterollama/planner.py) solves a 3-tier memory budget:
- Decouples logical prompt batching (`batch = 512`) from physical microbatch execution (`ubatch = 64..128`), shrinking CUDA scratch buffers by `350–450 MiB`.
- Compiles CUDA **FlashAttention across all quantized KV types (`GGML_CUDA_FA_QUANTS=all`)**, compressing KV caches to `q4_0` (`0.5625 bytes/elem`, **72% reduction** vs `FP16`) or `q8_0` (**47% reduction**).

### Pillar III: Asymmetric Tensor Disaggregation (*ktransformers*, SOSP 2025; *NEO*, 2025)
Not all tensors deliver equal FLOPs-per-byte in scarce VRAM:
- **Embedding Disaggregation (`token_embd.weight=CPU`)**: Input token lookup is an `O(1)` row gather (`20 KB` copied per token, `0` matrix multiplications). Pinning `token_embd.weight` to host RAM reclaims `400+ MiB` of VRAM on 152k-vocabulary models (`Qwen2.5`, `Llama-3`) with zero latency penalty.
- **Output Head & Contiguous Min-Split Packing**: Keeps oversized `Q6_K` vocabulary projection heads (`610 MiB` on `Qwen2.5-14B`) off 4 GB GPUs so `+4` full transformer layers fit into VRAM while keeping PCIe graph splits at `3`.
- **Long-Context Attention-First & MoE Routing**: At long contexts (`>= 8192`) or in `asymmetric-attn` mode, places **100% of Attention + KV caches across all layers in VRAM** while offloading overflowing `ffn_*` or Mixture-of-Experts (`ffn_*_exps`) banks to CPU.

### Pillar IV: 3-Tier NVMe Elastic Streaming & Closed-Loop OOM Auto-Heal
To allow users to load **32B or 70B+ models on 16 GiB laptops without running out of memory**:
- [`memory_guard.py`](../src/betterollama/memory_guard.py) separates non-reclaimable anonymous heap allocations (clamped strictly below `MemAvailable + 50% SwapFree - 1.2 GiB`) from clean file-backed `mmap` weight pages.
- Issues direct `libc` `posix_fadvise(..., POSIX_FADV_SEQUENTIAL)` hints on ultra-large GGUF blobs so the Linux VFS streams sequential readahead windows off NVMe and reclaims behind-cursor clean pages in `O(1)` without swap thrashing.
- [`runner.py`](../src/betterollama/runner.py) wraps backend startup in a **Closed-Loop Auto-Heal Supervisor**: if another application grabs VRAM mid-load, `BetterOllama` catches the failure, re-queries NVML in `<100 us`, steps down the VRAM budget, and reloads automatically.

### Pillar V: Hardware Microarchitecture & SMT Cache-Thrash Prevention
- Compiles `ggml-cuda` natively for the exact detected GPU Compute Capability (`sm_86` on Ampere RTX 3050) with **`GGML_CUDA_FORCE_MMQ=ON`** (leveraging fast INT8 DP4A dot-product units rather than half-rate consumer FP16 Tensor Core accumulation).
- Parses `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` in [`hardware.py`](../src/betterollama/hardware.py) to compute an exact physical-core bitmask (e.g. `0x555` = cores `0,2,4,6,8,10` on Ryzen 5 5600H), eliminating SMT hyperthread L3 cache thrashing during decode while unlocking all logical threads during parallel batch verification.
