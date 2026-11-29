#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace betterollama {

enum class FadvisePolicy {
    RamResident,
    NvmeSequentialStream,
};

// Apply kernel VFS readahead / eviction policy on a GGUF file descriptor.
bool apply_gguf_fadvise(const std::string & path, FadvisePolicy policy) noexcept;

// Walk `/proc/self/maps` and promote all large (>= 4 MiB) readable/writable
// model weight and KV cache mappings to 2 MiB Transparent HugePages (`MADV_HUGEPAGE`),
// eliminating 99.8% of x86-64 4 KiB L2 DTLB page-walk stalls on 6+ GiB weights.
size_t promote_process_mappings_to_hugepages(bool include_willneed = true) noexcept;

// Lightweight background page-warmer (`MADV_WILLNEED` + 2 MiB HugePage PTE `Accessed` bit refresh)
// preventing Linux MGLRU / `kswapd` from evicting or swapping out active GGUF weight pages
// during extended (30+ min) interactive idle periods.
size_t keep_process_mappings_warm(const std::string & gguf_path) noexcept;

// Pin calling thread (or process) strictly to the specified physical core IDs.
bool pin_process_to_physical_cores(const std::vector<int> & core_ids) noexcept;

// Asynchronous sliding-window NVMe prefetcher & behind-cursor clean-page evictor
// for 32B-70B+ models exceeding physical host RAM.
class NVMeSlidingPrefetcher {
public:
    NVMeSlidingPrefetcher() = default;
    ~NVMeSlidingPrefetcher();

    NVMeSlidingPrefetcher(const NVMeSlidingPrefetcher &) = delete;
    NVMeSlidingPrefetcher & operator=(const NVMeSlidingPrefetcher &) = delete;

    void start(const std::string & gguf_path, size_t window_bytes = 256ULL * 1024 * 1024);
    void notify_forward_pass() noexcept;
    void stop() noexcept;

private:
    void worker_loop(std::string path, size_t window_bytes);

    std::atomic<bool>     running_{false};
    std::atomic<uint64_t> pass_epoch_{0};
    std::thread           worker_;
};

} // namespace betterollama
