"""Unit tests for direct registry identifier parsing, zero-copy cp, and ref-counted rm."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from betterollama.registry import copy_model, parse_ollama_identifier, remove_model
from betterollama.runner import parse_keep_alive


class TestRegistryAndStorage(unittest.TestCase):
    def test_parse_ollama_identifier(self) -> None:
        self.assertEqual(parse_ollama_identifier("qwen2.5-coder"), ("library", "qwen2.5-coder", "latest"))
        self.assertEqual(parse_ollama_identifier("qwen2.5-coder:7b"), ("library", "qwen2.5-coder", "7b"))
        self.assertEqual(
            parse_ollama_identifier("bartowski/qwen2.5:iq3_m"),
            ("bartowski", "qwen2.5", "iq3_m"),
        )

    def test_parse_keep_alive(self) -> None:
        self.assertEqual(parse_keep_alive("5m"), 300.0)
        self.assertEqual(parse_keep_alive("30s"), 30.0)
        self.assertEqual(parse_keep_alive(0), 0.0)
        self.assertGreater(parse_keep_alive(-1), 86400.0)

    def test_copy_and_refcounted_remove(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            old_env = os.environ.get("OLLAMA_MODELS")
            os.environ["OLLAMA_MODELS"] = tmpdir
            try:
                blobs_dir = os.path.join(tmpdir, "blobs")
                m_dir = os.path.join(tmpdir, "manifests", "registry.ollama.ai", "library", "demo")
                os.makedirs(blobs_dir)
                os.makedirs(m_dir)

                dg = "sha256:" + ("a" * 64)
                blob_file = os.path.join(blobs_dir, dg.replace(":", "-"))
                with open(blob_file, "wb") as fh:
                    fh.write(b"x" * 4096)

                manifest = {
                    "schemaVersion": 2,
                    "config": {"digest": dg, "size": 4096},
                    "layers": [
                        {
                            "mediaType": "application/vnd.ollama.image.model",
                            "digest": dg,
                            "size": 4096,
                        }
                    ],
                }
                with open(os.path.join(m_dir, "v1"), "w", encoding="utf-8") as fh:
                    json.dump(manifest, fh)

                # Copy demo:v1 -> demo:v2 (both reference same blob)
                copied_tag = copy_model("demo:v1", "demo:v2")
                self.assertEqual(copied_tag, "demo:v2")

                # Removing demo:v1 MUST NOT delete the shared blob while demo:v2 still needs it!
                _, freed1 = remove_model("demo:v1")
                self.assertEqual(freed1, 0)
                self.assertTrue(os.path.isfile(blob_file))

                # Removing demo:v2 now frees the unreferenced blob!
                _, freed2 = remove_model("demo:v2")
                self.assertEqual(freed2, 4096)
                self.assertFalse(os.path.exists(blob_file))
            finally:
                if old_env is None:
                    os.environ.pop("OLLAMA_MODELS", None)
                else:
                    os.environ["OLLAMA_MODELS"] = old_env


if __name__ == "__main__":
    unittest.main()
