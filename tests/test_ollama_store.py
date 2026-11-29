"""Unit tests for Ollama store discovery & live GGUF inspection integration."""

from __future__ import annotations

import unittest

from betterollama.gguf_inspector import inspect_gguf
from betterollama.ollama_store import find_compatible_draft_model, list_local_models


class TestOllamaStoreIntegration(unittest.TestCase):
    def test_discovers_local_models_if_present(self) -> None:
        models = list_local_models()
        for rec in models:
            prof = inspect_gguf(rec.gguf_path)
            self.assertGreater(prof.block_count, 0)
            self.assertGreater(prof.total_tensor_bytes, 0)

    def test_matches_qwen25_padded_vocab_draft_when_present(self) -> None:
        models = {m.tag: m for m in list_local_models()}
        if (
            "qwen2.5-coder:14b-instruct-q4_0" in models
            and "qwen2.5-coder:0.5b" in models
        ):
            target = models["qwen2.5-coder:14b-instruct-q4_0"]
            tprof = inspect_gguf(target.gguf_path)
            matched = find_compatible_draft_model(
                target=target,
                target_arch=tprof.architecture,
                target_vocab_size=tprof.vocab_size,
            )
            self.assertIsNotNone(matched)
            self.assertEqual(matched.tag, "qwen2.5-coder:0.5b")


if __name__ == "__main__":
    unittest.main()
