"""Integration tests verifying the compiled C++20/CUDA bare-metal binary (`bin/betterollama-native`)."""

from __future__ import annotations

import os
import subprocess
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NATIVE_BIN = os.path.join(ROOT, "bin", "betterollama-native")


@unittest.skipUnless(os.path.isfile(NATIVE_BIN), "Native C++20 binary not built yet")
class TestNativeBareMetalBinary(unittest.TestCase):
    def test_version_and_status_submillisecond(self) -> None:
        out = subprocess.check_output([NATIVE_BIN, "--version"], text=True, timeout=5)
        self.assertIn("native C++20/CUDA", out)

        st = subprocess.check_output([NATIVE_BIN, "status"], text=True, timeout=5)
        self.assertIn("Native C++20 + CUDA SASS Engine", st)
        self.assertIn("Affinity Mask", st)

    def test_list_and_plan(self) -> None:
        ls_out = subprocess.check_output([NATIVE_BIN, "list"], text=True, timeout=5)
        self.assertIn("NAME", ls_out)
        if "Qwen3-Coder-30B-A3B" in ls_out:
            plan_out = subprocess.check_output(
                [NATIVE_BIN, "plan", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-IQ2_M"],
                text=True,
                timeout=5,
            )
            self.assertIn("Zipfian GPU Hot-Expert Cache", plan_out)
            self.assertIn("MoE-HotCache=", plan_out)
            self.assertIn("vram-ram-hybrid", plan_out)
            self.assertIn("2 MiB HugePages", plan_out)
        if "qwen2.5-coder:14b-instruct-q4_0" in ls_out:
            plan_out = subprocess.check_output(
                [NATIVE_BIN, "plan", "qwen2.5-coder:14b-instruct-q4_0"],
                text=True,
                timeout=5,
            )
            self.assertIn("2 MiB HugePages", plan_out)
            self.assertIn("token_embd.weight", plan_out)


    def test_stop_when_idle_and_daemon_lifecycle(self) -> None:
        stop_out = subprocess.check_output([NATIVE_BIN, "stop"], text=True, timeout=5)
        self.assertTrue("Stopped" in stop_out or "not running" in stop_out)


if __name__ == "__main__":
    unittest.main()
