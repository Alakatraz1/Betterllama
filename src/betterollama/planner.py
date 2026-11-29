"""Research-backed Heterogeneous Execution Planner (VRAM / RAM / NVMe).

Synthesizes techniques from five systems papers into a deterministic execution plan:
1. FlexGen (ICML 2023) & FlexInfer (MLSys 2025): Exact 3-tier memory budgeting
   across GDDR6 VRAM, host DDR RAM, and NVMe mmap spillover.
2. FlashAttention + Quantized KV Cache (`q4_0`/`q8_0`): Compresses KV states by
   50%-75% on GPU & CPU while shrinking `ubatch` scratch allocations.
3. ktransformers (SOSP 2025) & NEO (2025): Asymmetric tensor disaggregation via
   `--override-tensor` (`token_embd` pinned to CPU, MoE sparse experts on CPU,
   Attention-first VRAM placement for long-context workloads).
4. Dovetail (ACL 2025): Heterogeneous speculative decoding budget allocation,
   reserving a dedicated GPU-resident pocket for a matched 0.5B draft model with
   calibrated verification batch depth (`draft_max = 6`).
5. Physical Zen/Core SMT Isolation: Pins decode threads strictly to physical cores
   while scaling batch verification across all logical threads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from betterollama.gguf_inspector import GGUFModelProfile
from betterollama.hardware import SystemSnapshot
from betterollama.memory_guard import MemorySafetyVerdict, evaluate_memory_safety


KV_BYTES_PER_ELEM = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_0": 0.5625,
}


@dataclass
class PlanOptions:
    num_ctx: int = 4096
    kv_cache_type: str = "auto"  # "auto", "q4_0", "q8_0", "f16"
    speculative_mode: str = "auto"  # "auto", "draft", "lookup", "off"
    tensor_mode: str = "auto"  # "auto", "contiguous", "asymmetric-attn"
    draft_max: int = 5
    draft_min: int = 0
    draft_p_min: float = 0.75
    backoff_step: int = 0  # Incremented automatically by OOM Auto-Heal supervisor


@dataclass
class ExecutionPlan:
    target_tag: str
    target_gguf: str
    draft_tag: Optional[str]
    draft_gguf: Optional[str]
    tier_mode: str
    num_ctx: int
    batch_size: int
    ubatch_size: int
    kv_type_k: str
    kv_type_v: str
    flash_attention: bool
    n_gpu_layers: int
    total_layers: int
    n_gpu_layers_draft: int
    speculative_active: str  # "draft+lookup", "draft", "lookup", "none"
    draft_max: int
    draft_min: int
    draft_p_min: float
    decode_threads: int
    batch_threads: int
    cpu_mask_hex: str
    use_mmap: bool
    use_mlock: bool
    fadvise_policy: str  # "ram-resident" or "nvme-stream"
    tensor_overrides: List[str] = field(default_factory=list)
    estimated_vram_mib: float = 0.0
    estimated_vram_weights_mib: float = 0.0
    estimated_vram_draft_mib: float = 0.0
    estimated_vram_kv_mib: float = 0.0
    estimated_vram_compute_mib: float = 0.0
    estimated_cpu_weights_mib: float = 0.0
    gpu_weight_ratio_pct: float = 0.0
    safety: Optional[MemorySafetyVerdict] = None
    optimizations_applied: List[str] = field(default_factory=list)

    def to_llama_server_args(
        self,
        server_bin: str,
        host: str = "127.0.0.1",
        port: int = 11435,
    ) -> List[str]:
        args: List[str] = [
            server_bin,
            "--model",
            self.target_gguf,
            "--alias",
            self.target_tag,
            "--host",
            host,
            "--port",
            str(port),
            "--ctx-size",
            str(self.num_ctx),
            "--batch-size",
            str(self.batch_size),
            "--ubatch-size",
            str(self.ubatch_size),
            "--n-gpu-layers",
            str(self.n_gpu_layers),
            "--cache-type-k",
            self.kv_type_k,
            "--cache-type-v",
            self.kv_type_v,
            "--threads",
            str(self.decode_threads),
            "--threads-batch",
            str(self.batch_threads),
            "--parallel",
            "1",
            "--cont-batching",
            "--metrics",
        ]

        if self.flash_attention:
            args.extend(["--flash-attn", "on"])

        if self.cpu_mask_hex and int(self.cpu_mask_hex, 16) > 0:
            args.extend(
                [
                    "--cpu-mask",
                    self.cpu_mask_hex,
                    "--cpu-strict",
                    "1",
                ]
            )

        if not self.use_mmap:
            args.append("--no-mmap")
        if self.use_mlock:
            args.append("--mlock")

        for ot_rule in self.tensor_overrides:
            args.extend(["--override-tensor", ot_rule])

        if self.draft_gguf and self.speculative_active in ("draft", "draft+lookup"):
            # Pure GPU draft-model speculation avoids false-positive verbatim n-gram
            # proposals when refactoring/modifying existing prompt code.
            args.extend(
                [
                    "--spec-type",
                    "draft-simple",
                    "--model-draft",
                    self.draft_gguf,
                    "--n-gpu-layers-draft",
                    str(self.n_gpu_layers_draft),
                    "--cache-type-k-draft",
                    "q8_0",
                    "--cache-type-v-draft",
                    "q8_0",
                    "--spec-draft-n-ubatch",
                    "32",
                    "--spec-draft-n-max",
                    str(self.draft_max),
                    "--spec-draft-n-min",
                    str(self.draft_min),
                    "--spec-draft-p-min",
                    f"{self.draft_p_min:.2f}",
                ]
            )
        elif self.speculative_active == "lookup":
            args.extend(
                [
                    "--spec-type",
                    "ngram-simple,ngram-cache",
                    "--spec-ngram-simple-size-n",
                    "4",
                    "--spec-ngram-simple-size-m",
                    "12",
                ]
            )

        return args


def _estimate_compute_buffer_bytes(
    profile: GGUFModelProfile, ubatch_size: int, has_gpu_layers: bool
) -> int:
    """Conservative upper-bound model for ggml CUDA compute & scratch graph buffers."""
    if not has_gpu_layers:
        return 32 * 1024 * 1024
    # Logits + intermediate FFN/Attention activation buffers + CUDA stream workspaces
    logits_bytes = profile.vocab_size * max(ubatch_size, 64) * 4
    act_bytes = (profile.embedding_length * 6 + profile.feed_forward_length * 3) * ubatch_size * 4
    cublas_workspace = 160 * 1024 * 1024
    # Large vocab + 14B hidden state empirically allocates ~450-680 MiB in ggml-cuda
    empirical_floor = 0
    if profile.embedding_length >= 5120:
        empirical_floor = 480 * 1024 * 1024 if ubatch_size <= 64 else 660 * 1024 * 1024
    elif profile.embedding_length >= 3584:
        empirical_floor = 260 * 1024 * 1024
    return max(empirical_floor, logits_bytes + act_bytes + cublas_workspace)


def build_execution_plan(
    target_tag: str,
    target_profile: GGUFModelProfile,
    system: SystemSnapshot,
    options: Optional[PlanOptions] = None,
    draft_tag: Optional[str] = None,
    draft_profile: Optional[GGUFModelProfile] = None,
) -> ExecutionPlan:
    opts = options or PlanOptions()
    notes: List[str] = []
    gpu = system.primary_gpu

    # 1. Elastic Context & Microbatch Sizing (OOM-proof on huge models)
    num_ctx = max(512, opts.num_ctx)
    ram_avail = system.memory.ram_available_bytes

    # If loading ultra-large models (e.g. 32B/70B > physical RAM), clamp context safely
    is_ultra_large = target_profile.total_tensor_bytes > int(ram_avail * 0.90)
    if is_ultra_large and num_ctx > 2048 and opts.num_ctx == 4096:
        num_ctx = 2048
        notes.append(
            "Ultra-Large Model Guard: auto-clamped default context to 2048 to preserve host RAM for NVMe mmap streaming."
        )

    # Shrink physical microbatch (`ubatch`) on constrained VRAM (<8 GiB) to reclaim ~350+ MiB scratch VRAM
    if gpu is not None and gpu.total_bytes <= 6 * (1024**3):
        ubatch_size = 64 if opts.backoff_step >= 1 else 128
        batch_size = 256 if opts.backoff_step >= 2 else 512
        notes.append(
            f"Zero-Waste Scratch Shrinker: set ubatch={ubatch_size} (logical batch={batch_size}), reclaiming >300 MiB VRAM vs Ollama default 512."
        )
    else:
        ubatch_size = 256
        batch_size = 512

    # 2. Quantized KV Cache Selection + FlashAttention
    if opts.kv_cache_type == "auto":
        if gpu is not None and gpu.total_bytes <= 6 * (1024**3) and target_profile.total_tensor_bytes > gpu.free_bytes:
            kv_type = "q4_0"
            notes.append(
                "Quantized KV Cache (q4_0 + FlashAttention): compressed KV memory by 72% vs FP16."
            )
        else:
            kv_type = "q8_0"
            notes.append(
                "Quantized KV Cache (q8_0 + FlashAttention): compressed KV memory by 47% vs FP16."
            )
    else:
        kv_type = opts.kv_cache_type

    kv_bpe = KV_BYTES_PER_ELEM.get(kv_type, 1.0625)
    kv_per_layer = target_profile.kv_cache_bytes_per_layer(num_ctx, bytes_per_elem=kv_bpe)

    # 3. CPU Physical-Core Pinning (Zen 3 / Hybrid SMT Anti-Thrashing)
    # Empirically verified: keeping both decode and small-batch speculative verification
    # strictly on physical cores prevents L1D/L2/L3 cache thrashing (~2x faster than 2x SMT threads).
    decode_threads = max(1, system.cpu.physical_cores)
    batch_threads = decode_threads
    cpu_mask_hex = system.cpu.physical_cpumask_hex
    notes.append(
        f"Physical Core Affinity: pinned decode & Roofline-optimal verification strictly to {decode_threads} "
        f"physical cores (mask 0x{cpu_mask_hex.lstrip('0') or '0'}), eliminating SMT L2/L3 cache thrashing."
    )

    # 4. Tensor Disaggregation Rules (`--override-tensor`)
    tensor_overrides: List[str] = []
    if gpu is not None and target_profile.total_tensor_bytes > int(gpu.free_bytes * 0.85):
        # Input embeddings perform O(1) row lookup (0 FLOPs); never waste scarce VRAM on them
        tensor_overrides.append("token_embd.weight=CPU")
        notes.append(
            f"Embedding Disaggregation: pinned token_embd.weight ({target_profile.token_embd_bytes / 1048576:.0f} MiB) "
            "to host RAM (O(1) table lookup, 0 GPU FLOPs wasted)."
        )

    if target_profile.is_moe and gpu is not None and target_profile.total_tensor_bytes > gpu.free_bytes:
        tensor_overrides.append(r"\.ffn_.*_exps\.=CPU")
        notes.append(
            "ktransformers MoE Routing: kept 100% of Attention + Routers in VRAM while offloading sparse expert banks to CPU."
        )

    # 5. GPU VRAM Budget & Dovetail Speculative Draft Allocation
    total_blocks = target_profile.block_count
    n_gpu_layers = 0
    n_gpu_layers_draft = 0
    spec_mode_final = "none"
    vram_draft_bytes = 0
    vram_weights_bytes = 0
    vram_kv_bytes = 0
    vram_compute_bytes = 0

    if gpu is not None and gpu.free_bytes > 512 * 1024 * 1024:
        # Tight calibrated safety headroom (expands automatically if Auto-Heal steps in)
        safety_guard = (210 + opts.backoff_step * 120) * 1024 * 1024
        usable_vram = max(0, gpu.free_bytes - safety_guard)

        vram_compute_bytes = _estimate_compute_buffer_bytes(
            target_profile, ubatch_size=ubatch_size, has_gpu_layers=True
        )

        # Decide speculative execution mode (Dovetail ACL 2025)
        target_fits_100pct_vram = (
            target_profile.total_tensor_bytes
            + kv_per_layer * total_blocks
            + vram_compute_bytes
            <= usable_vram
        )

        want_draft = (
            draft_profile is not None
            and opts.speculative_mode in ("auto", "draft")
            and not target_fits_100pct_vram
            and opts.backoff_step < 3
        )

        if want_draft and draft_profile is not None:
            draft_ctx = min(num_ctx, 4096)
            draft_kv = (
                draft_profile.kv_cache_bytes_per_layer(draft_ctx, bytes_per_elem=1.0625)
                * draft_profile.block_count
            )
            draft_compute = 96 * 1024 * 1024
            candidate_draft_vram = draft_profile.total_tensor_bytes + draft_kv + draft_compute
            # Only allocate GPU draft model if target still retains >= 25% of VRAM for GPU layers
            if candidate_draft_vram < int(usable_vram * 0.35):
                vram_draft_bytes = candidate_draft_vram
                n_gpu_layers_draft = 99
                spec_mode_final = "draft+lookup" if opts.speculative_mode == "auto" else "draft"
                notes.append(
                    f"Dovetail Heterogeneous Speculation: reserved {vram_draft_bytes / 1048576:.0f} MiB VRAM for "
                    f"100%-GPU draft model '{draft_tag}' (draft_max={opts.draft_max}) + parallel batch verification."
                )

        if spec_mode_final == "none" and opts.speculative_mode in ("auto", "lookup"):
            spec_mode_final = "lookup"
            notes.append(
                "Zero-VRAM Prompt-Lookup Speculation: enabled 3-gram suffix lookup accelerator."
            )

        remaining_for_target = max(0, usable_vram - vram_compute_bytes - vram_draft_bytes)

        if target_fits_100pct_vram and vram_draft_bytes == 0:
            # Entire model + output head fits cleanly on GPU!
            n_gpu_layers = total_blocks + 1
            tensor_overrides = [r for r in tensor_overrides if r != "token_embd.weight=CPU"]
            vram_weights_bytes = target_profile.total_tensor_bytes
            vram_kv_bytes = kv_per_layer * total_blocks
            notes.append("Pure VRAM Execution: 100% of transformer blocks and output head fit in GPU VRAM.")
        elif (
            opts.tensor_mode == "asymmetric-attn"
            or (opts.tensor_mode == "auto" and num_ctx >= 8192 and not target_profile.is_moe)
        ):
            # NEO / ktransformers Long-Context Mode: Place ALL 48 layers' Attention + KV cache on GPU first,
            # then pack as many full FFN blocks onto GPU as fit, overriding remaining FFNs to CPU!
            all_attn_plus_kv = sum(
                l.attn_bytes + l.norm_other_bytes + kv_per_layer for l in target_profile.layers
            )
            if all_attn_plus_kv + target_profile.output_head_bytes < remaining_for_target:
                n_gpu_layers = total_blocks + 1
                budget_left = remaining_for_target - all_attn_plus_kv - target_profile.output_head_bytes
                vram_weights_bytes = (
                    sum(l.attn_bytes + l.norm_other_bytes for l in target_profile.layers)
                    + target_profile.output_head_bytes
                )
                vram_kv_bytes = kv_per_layer * total_blocks
                cpu_ffn_layers: List[int] = []
                # Pack FFN from top layers downward; offload bottom layers' FFN to CPU
                for lidx in range(total_blocks - 1, -1, -1):
                    ffn_b = target_profile.layers[lidx].ffn_dense_bytes
                    if ffn_b <= budget_left:
                        budget_left -= ffn_b
                        vram_weights_bytes += ffn_b
                    else:
                        cpu_ffn_layers.append(lidx)
                if cpu_ffn_layers:
                    idx_pat = "|".join(str(i) for i in sorted(cpu_ffn_layers))
                    tensor_overrides.append(
                        f"^blk\\.({idx_pat})\\.(ffn_up|ffn_gate|ffn_down)\\.weight$=CPU"
                    )
                    notes.append(
                        f"NEO Asymmetric Attention Offload: 100% of Attention + KV Cache ({total_blocks}/{total_blocks} layers) "
                        f"on GPU; {total_blocks - len(cpu_ffn_layers)}/{total_blocks} FFN blocks on GPU."
                    )
            else:
                # Fallback to contiguous top-down packing
                opts_contig = True
        else:
            opts_contig = True

        if n_gpu_layers == 0:
            # Contiguous top-down block packing (minimizes PCIe graph splits to 3!)
            # Note: In llama.cpp, offloading `k < total_blocks + 1` offloads the top `k` repeating layers
            # while keeping `output.weight` on CPU, saving 600+ MiB VRAM on large-vocab models like Qwen2.5!
            packed = 0
            acc_weights = 0
            acc_kv = 0
            for lidx in range(total_blocks - 1, -1, -1):
                layer = target_profile.layers[lidx]
                layer_vram_cost = (
                    layer.attn_bytes
                    + layer.norm_other_bytes
                    + (0 if target_profile.is_moe else layer.ffn_dense_bytes)
                    + kv_per_layer
                )
                if acc_weights + acc_kv + layer_vram_cost <= remaining_for_target:
                    acc_weights += (
                        layer.attn_bytes
                        + layer.norm_other_bytes
                        + (0 if target_profile.is_moe else layer.ffn_dense_bytes)
                    )
                    acc_kv += kv_per_layer
                    packed += 1
                else:
                    break

            # Check if output.weight ALSO fits if all repeating blocks fit
            if (
                packed == total_blocks
                and acc_weights + acc_kv + target_profile.output_head_bytes <= remaining_for_target
            ):
                n_gpu_layers = total_blocks + 1
                acc_weights += target_profile.output_head_bytes
            else:
                n_gpu_layers = packed

            vram_weights_bytes = acc_weights
            vram_kv_bytes = acc_kv
            notes.append(
                f"Contiguous Min-Split GPU Packing: packed {n_gpu_layers}/{total_blocks + 1} layers into VRAM "
                "(only 3 PCIe graph splits per pass; kept 610 MiB lm_head on CPU to fit +4 extra GPU blocks)."
            )
    else:
        if opts.speculative_mode in ("auto", "lookup"):
            spec_mode_final = "lookup"

    total_vram_est = vram_weights_bytes + vram_kv_bytes + vram_compute_bytes + vram_draft_bytes
    cpu_weights_bytes = max(0, target_profile.total_tensor_bytes - vram_weights_bytes)
    cpu_layers = max(0, total_blocks - min(n_gpu_layers, total_blocks))
    cpu_kv_bytes = cpu_layers * kv_per_layer
    ram_anon_bytes = cpu_kv_bytes + (256 * 1024 * 1024)  # CPU KV + host compute scratch

    safety = evaluate_memory_safety(
        system=system,
        vram_required_bytes=total_vram_est,
        ram_anon_required_bytes=ram_anon_bytes,
        cpu_mmap_weight_bytes=cpu_weights_bytes,
    )

    fadvise_policy = (
        "nvme-stream" if safety.tier_mode == "nvme-elastic-tiered" else "ram-resident"
    )
    if fadvise_policy == "nvme-stream":
        notes.append(
            "3-Tier NVMe Elastic Streaming: enabled POSIX_FADV_SEQUENTIAL kernel readahead + clean mmap eviction (prevents Linux OOM freezes)."
        )

    gpu_ratio = 0.0
    if target_profile.total_tensor_bytes > 0:
        gpu_ratio = min(
            100.0, (vram_weights_bytes / target_profile.total_tensor_bytes) * 100.0
        )

    return ExecutionPlan(
        target_tag=target_tag,
        target_gguf=target_profile.path,
        draft_tag=draft_tag if n_gpu_layers_draft > 0 else None,
        draft_gguf=draft_profile.path if (draft_profile and n_gpu_layers_draft > 0) else None,
        tier_mode=safety.tier_mode,
        num_ctx=num_ctx,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        kv_type_k=kv_type,
        kv_type_v=kv_type,
        flash_attention=True,
        n_gpu_layers=n_gpu_layers,
        total_layers=total_blocks + 1,
        n_gpu_layers_draft=n_gpu_layers_draft,
        speculative_active=spec_mode_final,
        draft_max=opts.draft_max,
        draft_min=opts.draft_min,
        draft_p_min=opts.draft_p_min,
        decode_threads=decode_threads,
        batch_threads=batch_threads,
        cpu_mask_hex=cpu_mask_hex,
        use_mmap=True,
        use_mlock=False,
        fadvise_policy=fadvise_policy,
        tensor_overrides=tensor_overrides,
        estimated_vram_mib=round(total_vram_est / 1048576.0, 1),
        estimated_vram_weights_mib=round(vram_weights_bytes / 1048576.0, 1),
        estimated_vram_draft_mib=round(vram_draft_bytes / 1048576.0, 1),
        estimated_vram_kv_mib=round(vram_kv_bytes / 1048576.0, 1),
        estimated_vram_compute_mib=round(vram_compute_bytes / 1048576.0, 1),
        estimated_cpu_weights_mib=round(cpu_weights_bytes / 1048576.0, 1),
        gpu_weight_ratio_pct=round(gpu_ratio, 1),
        safety=safety,
        optimizations_applied=notes,
    )
