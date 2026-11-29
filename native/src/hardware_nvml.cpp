#include "hardware_nvml.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/statvfs.h>
#include <thread>

namespace fs = std::filesystem;

namespace betterollama {

namespace {

struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct NvmlUtilization {
    unsigned int gpu;
    unsigned int memory;
};

class NVMLDynamicLoader {
public:
    NVMLDynamicLoader() {
        for (const char * name : {"libnvidia-ml.so.1", "libnvidia-ml.so"}) {
            handle_ = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (handle_) {
                break;
            }
        }
        if (!handle_) {
            return;
        }

        init_fn_     = reinterpret_cast<int (*)()>(::dlsym(handle_, "nvmlInit_v2"));
        count_fn_    = reinterpret_cast<int (*)(unsigned int *)>(::dlsym(handle_, "nvmlDeviceGetCount_v2"));
        handle_fn_   = reinterpret_cast<int (*)(unsigned int, void **)>(::dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        name_fn_     = reinterpret_cast<int (*)(void *, char *, unsigned int)>(::dlsym(handle_, "nvmlDeviceGetName"));
        uuid_fn_     = reinterpret_cast<int (*)(void *, char *, unsigned int)>(::dlsym(handle_, "nvmlDeviceGetUUID"));
        mem_fn_      = reinterpret_cast<int (*)(void *, NvmlMemory *)>(::dlsym(handle_, "nvmlDeviceGetMemoryInfo"));
        cc_fn_       = reinterpret_cast<int (*)(void *, int *, int *)>(::dlsym(handle_, "nvmlDeviceGetCudaComputeCapability"));
        util_fn_     = reinterpret_cast<int (*)(void *, NvmlUtilization *)>(::dlsym(handle_, "nvmlDeviceGetUtilizationRates"));
        pwr_fn_      = reinterpret_cast<int (*)(void *, unsigned int *)>(::dlsym(handle_, "nvmlDeviceGetPowerUsage"));
        pwr_lim_fn_  = reinterpret_cast<int (*)(void *, unsigned int *)>(::dlsym(handle_, "nvmlDeviceGetEnforcedPowerLimit"));
        temp_fn_     = reinterpret_cast<int (*)(void *, int, unsigned int *)>(::dlsym(handle_, "nvmlDeviceGetTemperature"));
        pcie_gen_fn_ = reinterpret_cast<int (*)(void *, unsigned int *)>(::dlsym(handle_, "nvmlDeviceGetCurrPcieLinkGeneration"));
        pcie_wid_fn_ = reinterpret_cast<int (*)(void *, unsigned int *)>(::dlsym(handle_, "nvmlDeviceGetCurrPcieLinkWidth"));

        if (init_fn_ && init_fn_() == 0) {
            ready_ = true;
        }
    }

    std::vector<GPUDeviceInfo> query() const {
        std::vector<GPUDeviceInfo> out;
        if (!ready_ || !count_fn_ || !handle_fn_ || !mem_fn_) {
            return out;
        }
        unsigned int count = 0;
        if (count_fn_(&count) != 0) {
            return out;
        }

        for (unsigned int i = 0; i < count; ++i) {
            void * dev = nullptr;
            if (handle_fn_(i, &dev) != 0 || !dev) {
                continue;
            }
            GPUDeviceInfo info;
            info.index = static_cast<int>(i);

            char buf[96] = {0};
            if (name_fn_ && name_fn_(dev, buf, sizeof(buf)) == 0) {
                info.name = buf;
            }
            std::memset(buf, 0, sizeof(buf));
            if (uuid_fn_ && uuid_fn_(dev, buf, sizeof(buf)) == 0) {
                info.uuid = buf;
            }

            NvmlMemory mem{};
            if (mem_fn_(dev, &mem) == 0) {
                info.total_bytes = mem.total;
                info.free_bytes  = mem.free;
                info.used_bytes  = mem.used;
                if (mem.total > mem.free + mem.used) {
                    info.driver_reserved_bytes = mem.total - mem.free - mem.used;
                }
            }

            if (cc_fn_) {
                cc_fn_(dev, &info.cc_major, &info.cc_minor);
            }
            NvmlUtilization util{};
            if (util_fn_ && util_fn_(dev, &util) == 0) {
                info.gpu_util_pct = static_cast<int>(util.gpu);
                info.mem_util_pct = static_cast<int>(util.memory);
            }
            unsigned int pwr_mw = 0;
            if (pwr_fn_ && pwr_fn_(dev, &pwr_mw) == 0 && pwr_mw < 1000000U) {
                info.power_watts = static_cast<double>(pwr_mw) / 1000.0;
            }
            unsigned int lim_mw = 0;
            if (pwr_lim_fn_ && pwr_lim_fn_(dev, &lim_mw) == 0 && lim_mw < 1000000U) {
                info.power_limit_watts = static_cast<double>(lim_mw) / 1000.0;
            }
            unsigned int tc = 0;
            if (temp_fn_ && temp_fn_(dev, 0, &tc) == 0) {
                info.temperature_c = static_cast<int>(tc);
            }
            unsigned int pg = 0, pw = 0;
            if (pcie_gen_fn_ && pcie_gen_fn_(dev, &pg) == 0) {
                info.pcie_gen = static_cast<int>(pg);
            }
            if (pcie_wid_fn_ && pcie_wid_fn_(dev, &pw) == 0) {
                info.pcie_width = static_cast<int>(pw);
            }
            out.push_back(std::move(info));
        }
        return out;
    }

private:
    void * handle_ = nullptr;
    bool   ready_  = false;

    int (*init_fn_)()                                       = nullptr;
    int (*count_fn_)(unsigned int *)                        = nullptr;
    int (*handle_fn_)(unsigned int, void **)                = nullptr;
    int (*name_fn_)(void *, char *, unsigned int)           = nullptr;
    int (*uuid_fn_)(void *, char *, unsigned int)           = nullptr;
    int (*mem_fn_)(void *, NvmlMemory *)                    = nullptr;
    int (*cc_fn_)(void *, int *, int *)                     = nullptr;
    int (*util_fn_)(void *, NvmlUtilization *)              = nullptr;
    int (*pwr_fn_)(void *, unsigned int *)                  = nullptr;
    int (*pwr_lim_fn_)(void *, unsigned int *)              = nullptr;
    int (*temp_fn_)(void *, int, unsigned int *)            = nullptr;
    int (*pcie_gen_fn_)(void *, unsigned int *)             = nullptr;
    int (*pcie_wid_fn_)(void *, unsigned int *)             = nullptr;
};

NVMLDynamicLoader & nvml_instance() {
    static NVMLDynamicLoader inst;
    return inst;
}

std::string read_first_line(const fs::path & p) {
    std::ifstream fh(p);
    std::string s;
    if (fh.is_open() && std::getline(fh, s)) {
        while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) {
            s.pop_back();
        }
    }
    return s;
}

std::vector<int> parse_cpu_list(const std::string & spec) {
    std::set<int> uniq;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        auto dash = item.find('-');
        if (dash != std::string::npos) {
            int lo = std::atoi(item.substr(0, dash).c_str());
            int hi = std::atoi(item.substr(dash + 1).c_str());
            for (int k = lo; k <= hi; ++k) {
                uniq.insert(k);
            }
        } else if (!item.empty()) {
            uniq.insert(std::atoi(item.c_str()));
        }
    }
    return std::vector<int>(uniq.begin(), uniq.end());
}

uint64_t parse_cache_bytes(const std::string & raw) {
    if (raw.empty()) {
        return 0;
    }
    char unit = raw.back();
    uint64_t val = std::strtoull(raw.c_str(), nullptr, 10);
    if (unit == 'K' || unit == 'k') return val * 1024ULL;
    if (unit == 'M' || unit == 'm') return val * 1024ULL * 1024ULL;
    if (unit == 'G' || unit == 'g') return val * 1024ULL * 1024ULL * 1024ULL;
    return val;
}

} // namespace

uint64_t CPUTopologyInfo::physical_cpumask() const noexcept {
    uint64_t mask = 0;
    for (int id : physical_core_ids) {
        if (id >= 0 && id < 64) {
            mask |= (1ULL << id);
        }
    }
    return mask;
}

std::string CPUTopologyInfo::physical_cpumask_hex() const {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llx", static_cast<unsigned long long>(physical_cpumask()));
    return std::string(buf);
}

CPUTopologyInfo probe_cpu_topology() {
    CPUTopologyInfo topo;
    {
        std::ifstream cpuinfo("/proc/cpuinfo");
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.rfind("model name", 0) == 0) {
                auto colon = line.find(':');
                if (colon != std::string::npos) {
                    topo.model_name = line.substr(colon + 1);
                    while (!topo.model_name.empty() && topo.model_name.front() == ' ') {
                        topo.model_name.erase(topo.model_name.begin());
                    }
                    break;
                }
            }
        }
    }

    std::set<std::vector<int>> seen_groups;
    std::set<int> all_ids;
    std::set<int> phys_ids;

    const fs::path cpu_root("/sys/devices/system/cpu");
    if (fs::exists(cpu_root)) {
        for (const auto & entry : fs::directory_iterator(cpu_root)) {
            const std::string fname = entry.path().filename().string();
            if (fname.rfind("cpu", 0) != 0 || fname.size() <= 3 || !std::isdigit(fname[3])) {
                continue;
            }
            fs::path sib = entry.path() / "topology" / "thread_siblings_list";
            if (!fs::exists(sib)) {
                continue;
            }
            auto cpus = parse_cpu_list(read_first_line(sib));
            if (cpus.empty()) {
                continue;
            }
            for (int c : cpus) {
                all_ids.insert(c);
            }
            if (seen_groups.insert(cpus).second) {
                phys_ids.insert(cpus[0]);
            }
        }
    }

    if (all_ids.empty()) {
        int hc = static_cast<int>(std::thread::hardware_concurrency());
        if (hc <= 0) hc = 4;
        for (int i = 0; i < hc; ++i) all_ids.insert(i);
        for (int i = 0; i < std::max(1, hc / 2); ++i) phys_ids.insert(i);
    }

    topo.all_core_ids.assign(all_ids.begin(), all_ids.end());
    topo.physical_core_ids.assign(phys_ids.begin(), phys_ids.end());
    topo.logical_cores  = static_cast<int>(topo.all_core_ids.size());
    topo.physical_cores = static_cast<int>(topo.physical_core_ids.size());

    const fs::path cache_root("/sys/devices/system/cpu/cpu0/cache");
    if (fs::exists(cache_root)) {
        for (const auto & entry : fs::directory_iterator(cache_root)) {
            if (read_first_line(entry.path() / "level") == "3") {
                topo.l3_cache_bytes = parse_cache_bytes(read_first_line(entry.path() / "size"));
                break;
            }
        }
    }

    std::string gov = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    if (!gov.empty()) topo.governor = gov;
    std::string epp = read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference");
    if (!epp.empty()) topo.epp = epp;

    return topo;
}

MemoryTierInfo probe_memory_tiers(const std::string & storage_path) {
    MemoryTierInfo mem;
    std::ifstream fh("/proc/meminfo");
    std::string line;
    while (std::getline(fh, line)) {
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        uint64_t kb = std::strtoull(line.c_str() + colon + 1, nullptr, 10);
        uint64_t bytes = kb * 1024ULL;
        if (key == "MemTotal")      mem.ram_total_bytes = bytes;
        else if (key == "MemAvailable") mem.ram_available_bytes = bytes;
        else if (key == "MemFree")  mem.ram_free_bytes = bytes;
        else if (key == "SwapTotal") mem.swap_total_bytes = bytes;
        else if (key == "SwapFree") mem.swap_free_bytes = bytes;
    }
    if (mem.ram_available_bytes == 0) {
        mem.ram_available_bytes = mem.ram_free_bytes;
    }

    struct statvfs vfs {};
    if (::statvfs(storage_path.c_str(), &vfs) == 0) {
        mem.disk_free_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    }
    return mem;
}

std::vector<GPUDeviceInfo> probe_gpus() {
    return nvml_instance().query();
}

SystemSnapshot capture_system_snapshot(const std::string & storage_path) {
    SystemSnapshot snap;
    snap.cpu    = probe_cpu_topology();
    snap.memory = probe_memory_tiers(storage_path);
    snap.gpus   = probe_gpus();
    return snap;
}

} // namespace betterollama
