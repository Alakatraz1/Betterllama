"""Unit tests for CPU physical-core / SMT topology & bitmask generation."""

from __future__ import annotations

import unittest

from betterollama.hardware import CPUTopology, parse_cpu_list, probe_cpu_topology


class TestHardwareTopology(unittest.TestCase):
    def test_parse_cpu_list(self) -> None:
        self.assertEqual(parse_cpu_list("0-1"), [0, 1])
        self.assertEqual(parse_cpu_list("0,2,4-6,10"), [0, 2, 4, 5, 6, 10])

    def test_physical_cpumask_ryzen_smt(self) -> None:
        # Simulate AMD Ryzen 5 5600H: physical cores at even indices [0,2,4,6,8,10]
        topo = CPUTopology(
            model_name="AMD Ryzen 5 5600H",
            logical_cores=12,
            physical_cores=6,
            physical_core_ids=[0, 2, 4, 6, 8, 10],
            all_core_ids=list(range(12)),
            l3_cache_bytes=16 * 1024 * 1024,
            governor="performance",
            epp="performance",
        )
        # 2^0 + 2^2 + 2^4 + 2^6 + 2^8 + 2^10 = 1 + 4 + 16 + 64 + 256 + 1024 = 1365 = 0x555
        self.assertEqual(topo.physical_cpumask_hex, "0000000000000555")

    def test_live_cpu_probe(self) -> None:
        topo = probe_cpu_topology()
        self.assertGreaterEqual(topo.logical_cores, topo.physical_cores)
        self.assertGreaterEqual(topo.physical_cores, 1)


if __name__ == "__main__":
    unittest.main()
