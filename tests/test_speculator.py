"""Unit tests for Prompt-Lookup N-gram / Suffix Speculation Cache."""

from __future__ import annotations

import unittest

from betterollama.speculator import PromptLookupCache


class TestPromptLookupSpeculator(unittest.TestCase):
    def test_ngram_code_refactor_lookup(self) -> None:
        cache = PromptLookupCache(ngram_min=3, ngram_max=5)
        code_tokens = [
            "def",
            "compute_layer_budget",
            "(",
            "total_vram",
            ",",
            "driver_reserve",
            ")",
            ":",
            "return",
            "total_vram",
            "-",
            "driver_reserve",
        ]
        cache.ingest_tokens(code_tokens, draft_horizon=6)
        draft = cache.propose(["def", "compute_layer_budget", "("], max_draft=5)
        self.assertEqual(draft, ["total_vram", ",", "driver_reserve", ")", ":"])


if __name__ == "__main__":
    unittest.main()
