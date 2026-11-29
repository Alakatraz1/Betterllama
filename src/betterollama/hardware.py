"""Hardware topology, NVML GPU telemetry, and tiered system memory prober.

Provides microsecond-latency direct `ctypes` bindings to NVIDIA NVML (`libnvidia-ml.so.1`)
alongside Linux sysfs physical CPU core / SMT sibling discovery and `/proc/meminfo`
RAM + Swap + NVMe storage capacity accounting.
"""

from __future__ import annotations

import ctypes
import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


@dataclass(frozen=True)
class GPUDevice:
    index: int
    name: str
    uuid: str
    vendor: str  # "nvidia", "amd", "intel"
    total_bytes: int
    free_bytes: int
    used_bytes: int
    driver_reserved_bytes: int
    compute_capability: Tuple[int, int] = (0, 0)
    gpu_util_pct: int = 0
    mem_util_pct: int = 0
    power_watts: float = 0.0
    power_limit_watts: float = 0.0
    temperature_c: int = 0
    pcie_gen: int = 0
    pcie_width: int = 0

    @property
    def total_mib(self) -> float:
        return self.total_bytes / (1024 * 1024)

    @property
    def free_mib(self) -> float:
        return self.free_bytes / (1024 * 1024)

    @property
    def used_mib(self) -> float:
        return self.used_bytes / (1024 * 1024)

    @property
    def sm_arch(self) -> str:
        if self.compute_capability != (0, 0):
            return f"{self.compute_capability[0]}{self.compute_capability[1]}"
        return ""


@dataclass(frozen=True)
class CPUTopology:
    model_name: str
    logical_cores: int
    physical_cores: int
    physical_core_ids: List[int]
    all_core_ids: List[int]
    l3_cache_bytes: int
    governor: str
    epp: str

    @property
    def physical_cpumask_hex(self) -> str:
        """Bitmask selecting strictly one hardware thread per physical core.

        Avoids SMT sibling contention and L1/L2/L3 cache thrashing during
        memory-bandwidth-bound autoregressive matrix-vector multiplication.
        """
        mask = 0
        for cpu_id in self.physical_core_ids:
            if 0 <= cpu_id < 64:
                mask |= 1 << cpu_id
        return f"{mask:016x}"


@dataclass(frozen=True)
class MemoryTierState:
    ram_total_bytes: int
    ram_available_bytes: int
    ram_free_bytes: int
    swap_total_bytes: int
    swap_free_bytes: int
    disk_free_bytes: int

    @property
    def ram_total_gib(self) -> float:
        return self.ram_total_bytes / (1024**3)

    @property
    def ram_available_gib(self) -> float:
        return self.ram_available_bytes / (1024**3)

    @property
    def swap_free_gib(self) -> float:
        return self.swap_free_bytes / (1024**3)

    @property
    def disk_free_gib(self) -> float:
        return self.disk_free_bytes / (1024**3)


@dataclass(frozen=True)
class SystemSnapshot:
    cpu: CPUTopology
    memory: MemoryTierState
    gpus: List[GPUDevice] = field(default_factory=list)

    @property
    def primary_gpu(self) -> Optional[GPUDevice]:
        return self.gpus[0] if self.gpus else None


class _NVMLBridge:
    """Direct ctypes interface to libnvidia-ml.so.1 for sub-100us GPU telemetry."""

    def __init__(self) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._initialized = False
        for candidate in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.CDLL(candidate)
                if lib.nvmlInit_v2() == 0:
                    self._lib = lib
                    self._initialized = True
                    break
            except OSError:
                continue

    @property
    def available(self) -> bool:
        return self._initialized and self._lib is not None

    def query_devices(self) -> List[GPUDevice]:
        if not self.available or self._lib is None:
            return []
        lib = self._lib
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            return []

        devices: List[GPUDevice] = []
        for idx in range(count.value):
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                continue

            name_buf = ctypes.create_string_buffer(96)
            lib.nvmlDeviceGetName(handle, name_buf, ctypes.c_uint(96))
            name = name_buf.value.decode("utf-8", errors="replace")

            uuid_buf = ctypes.create_string_buffer(96)
            lib.nvmlDeviceGetUUID(handle, uuid_buf, ctypes.c_uint(96))
            uuid = uuid_buf.value.decode("utf-8", errors="replace")

            mem = _NvmlMemory()
            lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))

            cc_major = ctypes.c_int(0)
            cc_minor = ctypes.c_int(0)
            if hasattr(lib, "nvmlDeviceGetCudaComputeCapability"):
                lib.nvmlDeviceGetCudaComputeCapability(
                    handle, ctypes.byref(cc_major), ctypes.byref(cc_minor)
                )

            util = _NvmlUtilization()
            if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) != 0:
                util.gpu = 0
                util.memory = 0

            pwr_mw = ctypes.c_uint(0)
            pwr_w = 0.0
            if lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(pwr_mw)) == 0:
                pwr_w = pwr_mw.value / 1000.0

            limit_mw = ctypes.c_uint(0)
            limit_w = 0.0
            if lib.nvmlDeviceGetEnforcedPowerLimit(handle, ctypes.byref(limit_mw)) == 0:
                limit_w = limit_mw.value / 1000.0

            temp_c = ctypes.c_uint(0)
            if lib.nvmlDeviceGetTemperature(handle, ctypes.c_uint(0), ctypes.byref(temp_c)) != 0:
                temp_c.value = 0

            pcie_gen = ctypes.c_uint(0)
            pcie_width = ctypes.c_uint(0)
            if hasattr(lib, "nvmlDeviceGetCurrPcieLinkGeneration"):
                lib.nvmlDeviceGetCurrPcieLinkGeneration(handle, ctypes.byref(pcie_gen))
            if hasattr(lib, "nvmlDeviceGetCurrPcieLinkWidth"):
                lib.nvmlDeviceGetCurrPcieLinkWidth(handle, ctypes.byref(pcie_width))

            driver_reserved = max(0, int(mem.total) - int(mem.free) - int(mem.used))

            devices.append(
                GPUDevice(
                    index=idx,
                    name=name,
                    uuid=uuid,
                    vendor="nvidia",
                    total_bytes=int(mem.total),
                    free_bytes=int(mem.free),
                    used_bytes=int(mem.used),
                    driver_reserved_bytes=driver_reserved,
                    compute_capability=(cc_major.value, cc_minor.value),
                    gpu_util_pct=int(util.gpu),
                    mem_util_pct=int(util.memory),
                    power_watts=round(pwr_w, 2),
                    power_limit_watts=round(limit_w, 2),
                    temperature_c=int(temp_c.value),
                    pcie_gen=int(pcie_gen.value),
                    pcie_width=int(pcie_width.value),
                )
            )
        return devices


_NVML = _NVMLBridge()


def parse_cpu_list(spec: str) -> List[int]:
    result: List[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            result.extend(range(int(lo), int(hi) + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


def _parse_cache_size(raw: str) -> int:
    raw = raw.strip().upper()
    if raw.endswith("K"):
        return int(raw[:-1]) * 1024
    if raw.endswith("M"):
        return int(raw[:-1]) * 1024 * 1024
    if raw.endswith("G"):
        return int(raw[:-1]) * 1024 * 1024 * 1024
    return int(raw) if raw.isdigit() else 0


def probe_cpu_topology() -> CPUTopology:
    model_name = "Unknown CPU"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    model_name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    sibling_files = sorted(
        glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")
    )
    seen_groups = set()
    physical_ids: List[int] = []
    all_ids: List[int] = []

    for path in sibling_files:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cpus = parse_cpu_list(fh.read())
            if not cpus:
                continue
            all_ids.extend(cpus)
            group_key = tuple(cpus)
            if group_key not in seen_groups:
                seen_groups.add(group_key)
                physical_ids.append(cpus[0])
        except OSError:
            continue

    all_ids = sorted(set(all_ids))
    physical_ids = sorted(physical_ids)
    if not all_ids:
        logical = os.cpu_count() or 4
        all_ids = list(range(logical))
        physical_ids = list(range(max(1, logical // 2)))

    l3_bytes = 0
    for idx_dir in glob.glob("/sys/devices/system/cpu/cpu0/cache/index*"):
        try:
            with open(os.path.join(idx_dir, "level"), "r", encoding="utf-8") as fh:
                level = fh.read().strip()
            if level == "3":
                with open(os.path.join(idx_dir, "size"), "r", encoding="utf-8") as fh:
                    l3_bytes = _parse_cache_size(fh.read())
                break
        except OSError:
            continue

    governor = "unknown"
    epp = "unknown"
    try:
        with open(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r", encoding="utf-8"
        ) as fh:
            governor = fh.read().strip()
    except OSError:
        pass
    try:
        with open(
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
            "r",
            encoding="utf-8",
        ) as fh:
            epp = fh.read().strip()
    except OSError:
        pass

    return CPUTopology(
        model_name=model_name,
        logical_cores=len(all_ids),
        physical_cores=len(physical_ids),
        physical_core_ids=physical_ids,
        all_core_ids=all_ids,
        l3_cache_bytes=l3_bytes,
        governor=governor,
        epp=epp,
    )


def probe_memory_tiers(storage_path: str = "/") -> MemoryTierState:
    info = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val_match = re.search(r"(\d+)", parts[1])
                    if val_match:
                        info[key] = int(val_match.group(1)) * 1024
    except OSError:
        pass

    try:
        disk_usage = shutil.disk_usage(storage_path)
        disk_free = disk_usage.free
    except OSError:
        disk_free = 0

    return MemoryTierState(
        ram_total_bytes=info.get("MemTotal", 0),
        ram_available_bytes=info.get("MemAvailable", info.get("MemFree", 0)),
        ram_free_bytes=info.get("MemFree", 0),
        swap_total_bytes=info.get("SwapTotal", 0),
        swap_free_bytes=info.get("SwapFree", 0),
        disk_free_bytes=disk_free,
    )


def probe_gpus() -> List[GPUDevice]:
    devices = _NVML.query_devices()
    if devices:
        return devices

    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,uuid,memory.total,memory.free,memory.used,memory.reserved,compute_cap,utilization.gpu,utilization.memory,power.draw,power.max_limit,temperature.gpu,pcie.link.gen.current,pcie.link.width.current",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            )
            for line in out.strip().splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) < 8:
                    continue
                cc_parts = cols[7].split(".")
                cc = (
                    (int(cc_parts[0]), int(cc_parts[1]))
                    if len(cc_parts) == 2 and cc_parts[0].isdigit()
                    else (0, 0)
                )

                def _num(val: str, scale: float = 1.0) -> float:
                    try:
                        return float(val) * scale
                    except ValueError:
                        return 0.0

                devices.append(
                    GPUDevice(
                        index=int(_num(cols[0])),
                        name=cols[1],
                        uuid=cols[2],
                        vendor="nvidia",
                        total_bytes=int(_num(cols[3], 1024 * 1024)),
                        free_bytes=int(_num(cols[4], 1024 * 1024)),
                        used_bytes=int(_num(cols[5], 1024 * 1024)),
                        driver_reserved_bytes=int(_num(cols[6], 1024 * 1024)),
                        compute_capability=cc,
                        gpu_util_pct=int(_num(cols[8])) if len(cols) > 8 else 0,
                        mem_util_pct=int(_num(cols[9])) if len(cols) > 9 else 0,
                        power_watts=_num(cols[10]) if len(cols) > 10 else 0.0,
                        power_limit_watts=_num(cols[11]) if len(cols) > 11 else 0.0,
                        temperature_c=int(_num(cols[12])) if len(cols) > 12 else 0,
                        pcie_gen=int(_num(cols[13])) if len(cols) > 13 else 0,
                        pcie_width=int(_num(cols[14])) if len(cols) > 14 else 0,
                    )
                )
        except Exception:
            pass
    return devices


def capture_system_snapshot(storage_path: str = "/") -> SystemSnapshot:
    return SystemSnapshot(
        cpu=probe_cpu_topology(),
        memory=probe_memory_tiers(storage_path=storage_path),
        gpus=probe_gpus(),
    )
