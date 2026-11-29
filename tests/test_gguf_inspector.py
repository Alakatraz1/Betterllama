"""Unit tests for binary GGUF v2/v3 header & tensor footprint inspection."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest

from betterollama.gguf_inspector import GGUF_MAGIC, compute_tensor_bytes, inspect_gguf


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class TestGGUFInspector(unittest.TestCase):
    def test_compute_tensor_bytes_q4_0_and_f16(self) -> None:
        # Q4_0: block=32, bytes=18 -> 5120 / 32 = 160 blocks -> 160 * 18 * 5120 = 14,745,600 bytes
        self.assertEqual(compute_tensor_bytes((5120, 5120), 2), 160 * 18 * 5120)
        # F16: 2 bytes/elem
        self.assertEqual(compute_tensor_bytes((5120,), 1), 10240)

    def test_synthetic_gguf_v3_parsing(self) -> None:
        buf = bytearray()
        buf += GGUF_MAGIC
        buf += struct.pack("<I", 3)  # version 3
        buf += struct.pack("<QQ", 4, 4)  # 4 tensors, 4 KV pairs

        # KV 1: general.architecture = "qwen2"
        buf += _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("qwen2")
        # KV 2: qwen2.block_count = 2 (UINT32)
        buf += _pack_str("qwen2.block_count") + struct.pack("<I", 4) + struct.pack("<I", 2)
        # KV 3: qwen2.embedding_length = 1024 (UINT32)
        buf += _pack_str("qwen2.embedding_length") + struct.pack("<I", 4) + struct.pack("<I", 1024)
        # KV 4: qwen2.attention.head_count_kv = 4 (UINT32)
        buf += _pack_str("qwen2.attention.head_count_kv") + struct.pack("<I", 4) + struct.pack("<I", 4)

        # Tensor 0: token_embd.weight [1024, 32000] Q4_0 (type=2)
        buf += _pack_str("token_embd.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 1024, 32000) + struct.pack("<IQ", 2, 0)
        # Tensor 1: blk.0.attn_q.weight [1024, 1024] Q4_0
        buf += _pack_str("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 1024, 1024) + struct.pack("<IQ", 2, 1024)
        # Tensor 2: blk.0.ffn_up.weight [1024, 4096] Q4_0
        buf += _pack_str("blk.0.ffn_up.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 1024, 4096) + struct.pack("<IQ", 2, 2048)
        # Tensor 3: output.weight [1024, 32000] Q6_K (type=14)
        buf += _pack_str("output.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 1024, 32000) + struct.pack("<IQ", 14, 4096)

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            tf.write(buf)
            tpath = tf.name

        try:
            prof = inspect_gguf(tpath)
            self.assertEqual(prof.version, 3)
            self.assertEqual(prof.architecture, "qwen2")
            self.assertEqual(prof.block_count, 2)
            self.assertEqual(prof.embedding_length, 1024)
            self.assertEqual(prof.head_count_kv, 4)
            self.assertGreater(prof.token_embd_bytes, 0)
            self.assertGreater(prof.output_head_bytes, 0)
            self.assertGreater(prof.layers[0].attn_bytes, 0)
            self.assertGreater(prof.layers[0].ffn_dense_bytes, 0)
        finally:
            os.unlink(tpath)


if __name__ == "__main__":
    unittest.main()
