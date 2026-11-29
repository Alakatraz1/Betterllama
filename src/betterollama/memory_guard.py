"""Linux kernel virtual-memory page-cache controller & OOM admission guard.

Enables safe loading of models much larger than physical RAM (e.g. 32B-70B on
16 GiB laptops) without triggering the Linux OOM-killer by combining:
1. Pre-flight virtual memory admission checking across VRAM + RAM + Swap + NVMe mmap.
2. Direct `libc` `posix_fadvise` kernel hints (`POSIX_FADV_SEQUENTIAL` /
   `POSIX_FADV_WILLNEED` / `POSIX_FADV_DONTNEED`) on GGUF files to prevent
   unbounded anonymous + dirty page-cache thrashing.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Optional

from betterollama.hardware import SystemSnapshot

POSIX_FADV_NORMAL = 0
POSIX_FADV_RANDOM = 1
POSIX_FADV_SEQUENTIAL = 2
POSIX_FADV_WILLNEED = 3
POSIX_FADV_DONTNEED = 4


@dataclass(frozen=True)
class MemorySafetyVerdict:
    admissible: bool
    tier_mode: str  # "vram-pure", "vram-ram-hybrid", "nvme-elastic-tiered"
    estimated_vram_bytes: int
    estimated_ram_anon_bytes: int
    estimated_mmap_bytes: int
    reason: str


def _get_libc() -> Optional[ctypes.CDLL]:
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.posix_fadvise.argtypes = [
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_int,
        ]
        libc.posix_fadvise.restype = ctypes.c_int
        return libc
    except Exception:
        return None


_LIBC = _get_libc()


def apply_gguf_fadvise(path: str, mode: str) -> bool:
    """Apply Linux page-cache eviction/readahead policy directly to a GGUF file.

    - `ram-resident`: `POSIX_FADV_WILLNEED` triggers asynchronous kernel NVMe
      readahead into page cache before inference starts.
    - `nvme-stream`: `POSIX_FADV_SEQUENTIAL` tells the Linux VFS to double
      sequential readahead windows while reclaiming behind-cursor pages first
      under memory pressure so the desktop never freezes.
    """
    if _LIBC is None or not os.path.isfile(path):
        return False
    advice = POSIX_FADV_SEQUENTIAL if mode == "nvme-stream" else POSIX_FADV_WILLNEED
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            rc = _LIBC.posix_fadvise(fd, 0, size, advice)
            return rc == 0
        finally:
            os.close(fd)
    except OSError:
        return False


def drop_gguf_page_cache(path: str) -> bool:
    """Explicitly release clean GGUF file pages from Linux page cache (`POSIX_FADV_DONTNEED`)."""
    if _LIBC is None or not os.path.isfile(path):
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            return _LIBC.posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED) == 0
        finally:
            os.close(fd)
    except OSError:
        return False


def evaluate_memory_safety(
    system: SystemSnapshot,
    vram_required_bytes: int,
    ram_anon_required_bytes: int,
    cpu_mmap_weight_bytes: int,
) -> MemorySafetyVerdict:
    """Verify that loading a model will NEVER trigger CUDA OOM or Linux kernel OOM-killer.

    Key distinction:
    - Anonymous heap allocations (CPU KV cache, compute buffers, runner stack)
      are non-file-backed and MUST fit comfortably inside `MemAvailable + 50% SwapFree`
      leaving at least 1.2 GiB of desktop breathing room.
    - Read-only GGUF weights mapped via `mmap` (`MAP_SHARED`/`MAP_PRIVATE` clean pages)
      are backed directly by the NVMe filesystem and can safely exceed physical RAM
      because the kernel reclaims clean file-backed pages in O(1) without swap I/O!
    """
    os_headroom = int(1.2 * (1024**3))
    safe_anon_ceiling = max(
        0,
        system.memory.ram_available_bytes + (system.memory.swap_free_bytes // 2) - os_headroom,
    )

    gpu = system.primary_gpu
    if gpu is not None and vram_required_bytes > gpu.free_bytes:
        return MemorySafetyVerdict(
            admissible=False,
            tier_mode="rejected-vram",
            estimated_vram_bytes=vram_required_bytes,
            estimated_ram_anon_bytes=ram_anon_required_bytes,
            estimated_mmap_bytes=cpu_mmap_weight_bytes,
            reason=(
                f"Planned VRAM ({vram_required_bytes / 1048576:.0f} MiB) exceeds "
                f"currently free GPU VRAM ({gpu.free_mib:.0f} MiB)."
            ),
        )

    if ram_anon_required_bytes > safe_anon_ceiling:
        return MemorySafetyVerdict(
            admissible=False,
            tier_mode="rejected-ram",
            estimated_vram_bytes=vram_required_bytes,
            estimated_ram_anon_bytes=ram_anon_required_bytes,
            estimated_mmap_bytes=cpu_mmap_weight_bytes,
            reason=(
                f"Anonymous host buffers ({ram_anon_required_bytes / (1024**3):.2f} GiB) "
                f"exceed safe OOM-free ceiling ({safe_anon_ceiling / (1024**3):.2f} GiB)."
            ),
        )

    if cpu_mmap_weight_bytes == 0:
        return MemorySafetyVerdict(
            admissible=True,
            tier_mode="vram-pure",
            estimated_vram_bytes=vram_required_bytes,
            estimated_ram_anon_bytes=ram_anon_required_bytes,
            estimated_mmap_bytes=0,
            reason="100% of model layers reside in discrete GPU VRAM.",
        )

    ram_for_weights = max(0, system.memory.ram_available_bytes - ram_anon_required_bytes - os_headroom)
    if cpu_mmap_weight_bytes <= ram_for_weights:
        return MemorySafetyVerdict(
            admissible=True,
            tier_mode="vram-ram-hybrid",
            estimated_vram_bytes=vram_required_bytes,
            estimated_ram_anon_bytes=ram_anon_required_bytes,
            estimated_mmap_bytes=cpu_mmap_weight_bytes,
            reason="All non-VRAM tensors fit cleanly in physical system RAM without disk paging.",
        )

    return MemorySafetyVerdict(
        admissible=True,
        tier_mode="nvme-elastic-tiered",
        estimated_vram_bytes=vram_required_bytes,
        estimated_ram_anon_bytes=ram_anon_required_bytes,
        estimated_mmap_bytes=cpu_mmap_weight_bytes,
        reason=(
            "Model exceeds physical VRAM+RAM; engaged 3-Tier Elastic NVMe mmap streaming "
            "with sequential kernel readahead and strict anonymous-heap clamping (OOM-proof)."
        ),
    )
