#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace betterollama {

struct GPUDeviceInfo {
    int         index                 = 0;
    std::string name;
    std::string uuid;
    uint64_t    total_bytes           = 0;
    uint64_t    free_bytes            = 0;
    uint64_t    used_bytes            = 0;
    uint64_t    driver_reserved_bytes = 0;
    int         cc_major              = 0;
    int         cc_minor              = 0;
    int         gpu_util_pct          = 0;
    int         mem_util_pct          = 0;
    double      power_watts           = 0.0;
    double      power_limit_watts     = 0.0;
    int         temperature_c         = 0;
    int         pcie_gen              = 0;
    int         pcie_width            = 0;

    double total_mib() const noexcept { return static_cast<double>(total_bytes) / (1024.0 * 1024.0); }
    double free_mib()  const noexcept { return static_cast<double>(free_bytes)  / (1024.0 * 1024.0); }
    double used_mib()  const noexcept { return static_cast<double>(used_bytes)  / (1024.0 * 1024.0); }
};

struct CPUTopologyInfo {
    std::string      model_name = "Unknown CPU";
    int              logical_cores = 1;
    int              physical_cores = 1;
    std::vector<int> physical_core_ids;
    std::vector<int> all_core_ids;
    uint64_t         l3_cache_bytes = 0;
    std::string      governor = "unknown";
    std::string      epp = "unknown";

    uint64_t physical_cpumask() const noexcept;
    std::string physical_cpumask_hex() const;
};

struct MemoryTierInfo {
    uint64_t ram_total_bytes     = 0;
    uint64_t ram_available_bytes = 0;
    uint64_t ram_free_bytes      = 0;
    uint64_t swap_total_bytes    = 0;
    uint64_t swap_free_bytes     = 0;
    uint64_t disk_free_bytes     = 0;

    double ram_total_gib()     const noexcept { return static_cast<double>(ram_total_bytes)     / (1024.0 * 1024.0 * 1024.0); }
    double ram_available_gib() const noexcept { return static_cast<double>(ram_available_bytes) / (1024.0 * 1024.0 * 1024.0); }
    double swap_free_gib()     const noexcept { return static_cast<double>(swap_free_bytes)     / (1024.0 * 1024.0 * 1024.0); }
    double disk_free_gib()     const noexcept { return static_cast<double>(disk_free_bytes)     / (1024.0 * 1024.0 * 1024.0); }
};

struct SystemSnapshot {
    CPUTopologyInfo            cpu;
    MemoryTierInfo             memory;
    std::vector<GPUDeviceInfo> gpus;

    const GPUDeviceInfo * primary_gpu() const noexcept {
        return gpus.empty() ? nullptr : &gpus[0];
    }
};

CPUTopologyInfo            probe_cpu_topology();
MemoryTierInfo             probe_memory_tiers(const std::string & storage_path = "/");
std::vector<GPUDeviceInfo> probe_gpus();
SystemSnapshot             capture_system_snapshot(const std::string & storage_path = "/");

} // namespace betterollama
