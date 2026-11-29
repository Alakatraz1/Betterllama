"""Unit tests for the Heterogeneous Execution Planner across 14B, 70B, and MoE models."""

from __future__ import annotations

import unittest

from betterollama.gguf_inspector import GGUFModelProfile, LayerFootprint
from betterollama.hardware import CPUTopology, GPUDevice, MemoryTierState, SystemSnapshot
from betterollama.planner import PlanOptions, build_execution_plan


def _mock_rtx3050_laptop() -> SystemSnapshot:
    return SystemSnapshot(
        cpu=CPUTopology(
            model_name="AMD Ryzen 5 5600H",
            logical_cores=12,
            physical_cores=6,
            physical_core_ids=[0, 2, 4, 6, 8, 10],
            all_core_ids=list(range(12)),
            l3_cache_bytes=16 * 1024 * 1024,
            governor="powersave",
            epp="balance_performance",
        ),
        memory=MemoryTierState(
            ram_total_bytes=15 * (1024**3),
            ram_available_bytes=10 * (1024**3),
            ram_free_bytes=2 * (1024**3),
            swap_total_bytes=18 * (1024**3),
            swap_free_bytes=18 * (1024**3),
            disk_free_bytes=120 * (1024**3),
        ),
        gpus=[
            GPUDevice(
                index=0,
                name="NVIDIA GeForce RTX 3050 Laptop GPU",
                uuid="GPU-MOCK",
                vendor="nvidia",
                total_bytes=4096 * 1048576,
                free_bytes=3770 * 1048576,
                used_bytes=2 * 1048576,
                driver_reserved_bytes=324 * 1048576,
                compute_capability=(8, 6),
            )
        ],
    )


def _mock_14b_profile() -> GGUFModelProfile:
    layers = [
        LayerFootprint(
            index=i,
            attn_bytes=36 * 1048576,
            ffn_dense_bytes=112 * 1048576,
            norm_other_bytes=1 * 1048576,
        )
        for i in range(48)
    ]
    total_layer_bytes = sum(l.total_bytes for l in layers)
    embd = 420 * 1048576
    out = 610 * 1048576
    return GGUFModelProfile(
        path="/mock/qwen2.5-coder-14b-q4_0.gguf",
        file_size_bytes=total_layer_bytes + embd + out,
        version=3,
        architecture="qwen2",
        name="Qwen2.5 Coder 14B",
        block_count=48,
        context_length=32768,
        embedding_length=5120,
        feed_forward_length=13824,
        head_count=40,
        head_count_kv=8,
        head_dim_k=128,
        head_dim_v=128,
        vocab_size=152064,
        expert_count=0,
        expert_used_count=0,
        dominant_quant="Q4_0",
        total_parameters=14_770_000_000,
        total_tensor_bytes=total_layer_bytes + embd + out,
        token_embd_bytes=embd,
        output_head_bytes=out,
        layers=layers,
    )


def _mock_05b_draft() -> GGUFModelProfile:
    layers = [
        LayerFootprint(index=i, attn_bytes=4 * 1048576, ffn_dense_bytes=9 * 1048576)
        for i in range(24)
    ]
    total = sum(l.total_bytes for l in layers) + 75 * 1048576
    return GGUFModelProfile(
        path="/mock/qwen2.5-coder-0.5b.gguf",
        file_size_bytes=total,
        version=3,
        architecture="qwen2",
        name="Qwen2.5 Coder 0.5B",
        block_count=24,
        context_length=32768,
        embedding_length=896,
        feed_forward_length=4864,
        head_count=14,
        head_count_kv=2,
        head_dim_k=64,
        head_dim_v=64,
        vocab_size=152064,
        expert_count=0,
        expert_used_count=0,
        dominant_quant="Q4_K",
        total_parameters=494_000_000,
        total_tensor_bytes=total,
        token_embd_bytes=40 * 1048576,
        output_head_bytes=35 * 1048576,
        layers=layers,
    )


class TestExecutionPlanner(unittest.TestCase):
    def test_14b_with_dovetail_draft_fits_4gb_vram_without_oom(self) -> None:
        sys_snap = _mock_rtx3050_laptop()
        target = _mock_14b_profile()
        draft = _mock_05b_draft()

        plan = build_execution_plan(
            target_tag="qwen2.5-coder:14b-instruct-q4_0",
            target_profile=target,
            system=sys_snap,
            options=PlanOptions(num_ctx=4096),
            draft_tag="qwen2.5-coder:0.5b",
            draft_profile=draft,
        )
        self.assertTrue(plan.safety.admissible)
        self.assertEqual(plan.speculative_active, "draft+lookup")
        self.assertEqual(plan.n_gpu_layers_draft, 99)
        self.assertGreaterEqual(plan.n_gpu_layers, 12)
        self.assertLessEqual(plan.estimated_vram_mib, 3770.0)
        self.assertEqual(plan.kv_type_k, "q4_0")
        self.assertIn("token_embd.weight=CPU", plan.tensor_overrides)

    def test_ultra_large_70b_engages_nvme_elastic_tiering_safely(self) -> None:
        sys_snap = _mock_rtx3050_laptop()
        layers = [
            LayerFootprint(
                index=i, attn_bytes=95 * 1048576, ffn_dense_bytes=390 * 1048576
            )
            for i in range(80)
        ]
        tot = sum(l.total_bytes for l in layers) + 900 * 1048576
        prof_70b = GGUFModelProfile(
            path="/mock/llama3-70b-q4.gguf",
            file_size_bytes=tot,
            version=3,
            architecture="llama",
            name="Llama 70B",
            block_count=80,
            context_length=8192,
            embedding_length=8192,
            feed_forward_length=28672,
            head_count=64,
            head_count_kv=8,
            head_dim_k=128,
            head_dim_v=128,
            vocab_size=128256,
            expert_count=0,
            expert_used_count=0,
            dominant_quant="Q4_K",
            total_parameters=70_600_000_000,
            total_tensor_bytes=tot,
            token_embd_bytes=450 * 1048576,
            output_head_bytes=450 * 1048576,
            layers=layers,
        )

        plan = build_execution_plan(
            target_tag="llama3:70b",
            target_profile=prof_70b,
            system=sys_snap,
        )
        self.assertTrue(plan.safety.admissible)
        self.assertEqual(plan.tier_mode, "nvme-elastic-tiered")
        self.assertEqual(plan.fadvise_policy, "nvme-stream")
        self.assertEqual(plan.num_ctx, 2048)
        self.assertTrue(plan.use_mmap)
        self.assertFalse(plan.use_mlock)


if __name__ == "__main__":
    unittest.main()
