#include "linux_memory.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sched.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace betterollama {

bool apply_gguf_fadvise(const std::string & path, FadvisePolicy policy) noexcept {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }

    int advice = (policy == FadvisePolicy::NvmeSequentialStream)
                     ? POSIX_FADV_SEQUENTIAL
                     : POSIX_FADV_WILLNEED;
    int rc = ::posix_fadvise(fd, 0, st.st_size, advice);
    ::close(fd);
    return rc == 0;
}

size_t promote_process_mappings_to_hugepages(bool include_willneed) noexcept {
    std::ifstream maps("/proc/self/maps");
    if (!maps.is_open()) {
        return 0;
    }

    size_t promoted_bytes = 0;
    std::string line;
    constexpr size_t kMinRegionBytes = 4ULL * 1024 * 1024; // >= 4 MiB

    while (std::getline(maps, line)) {
        // Format: start-end perms offset dev inode pathname
        uintptr_t start = 0;
        uintptr_t end   = 0;
        char      perms[8] = {0};
        if (std::sscanf(line.c_str(), "%lx-%lx %7s", &start, &end, perms) != 3) {
            continue;
        }
        if (end <= start || (end - start) < kMinRegionBytes) {
            continue;
        }
        // Only advise readable non-executable data/mmap segments (skip .text and guard pages)
        if (perms[0] != 'r' || perms[2] == 'x') {
            continue;
        }
        // Skip device BAR mappings (e.g. /dev/nvidia*)
        if (line.find("/dev/") != std::string::npos) {
            continue;
        }

        void * addr = reinterpret_cast<void *>(start);
        size_t len  = static_cast<size_t>(end - start);

#ifdef MADV_HUGEPAGE
        if (::madvise(addr, len, MADV_HUGEPAGE) == 0) {
            promoted_bytes += len;
        }
#endif
        if (include_willneed && line.find("sha256-") != std::string::npos) {
            ::madvise(addr, len, MADV_WILLNEED);
        }
    }
    return promoted_bytes;
}

size_t keep_process_mappings_warm(const std::string & gguf_path) noexcept {
    if (gguf_path.empty()) {
        return 0;
    }

    // Check `/proc/meminfo` so we only warm pages when >= 600 MiB free/reclaimable headroom exists
    {
        std::ifstream mi("/proc/meminfo");
        std::string mline;
        while (std::getline(mi, mline)) {
            if (mline.rfind("MemAvailable:", 0) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(mline.c_str() + 13, "%llu", &kb) == 1 && kb < 600ULL * 1024ULL) {
                    return 0;
                }
                break;
            }
        }
    }

    // Trigger asynchronous kernel readahead for any clean GGUF pages reclaimed while idle
    apply_gguf_fadvise(gguf_path, FadvisePolicy::RamResident);

    std::string base = gguf_path;
    auto slash = base.rfind('/');
    if (slash != std::string::npos && slash + 1 < base.size()) {
        base = base.substr(slash + 1);
    }

    std::ifstream maps("/proc/self/maps");
    if (!maps.is_open()) {
        return 0;
    }

    size_t warmed_bytes = 0;
    volatile uint8_t acc_sink = 0;
    constexpr size_t kHugePageStride = 2ULL * 1024 * 1024; // 2 MiB stride (~0.3 ms total for 10 GiB)
    std::string line;

    while (std::getline(maps, line)) {
        if (line.find(base) == std::string::npos) {
            continue;
        }
        uintptr_t start = 0;
        uintptr_t end   = 0;
        char      perms[8] = {0};
        if (std::sscanf(line.c_str(), "%lx-%lx %7s", &start, &end, perms) != 3) {
            continue;
        }
        if (end <= start || perms[0] != 'r') {
            continue;
        }

        const size_t len = static_cast<size_t>(end - start);
        ::madvise(reinterpret_cast<void *>(start), len, MADV_WILLNEED);

        const volatile uint8_t * ptr = reinterpret_cast<const volatile uint8_t *>(start);
        for (size_t off = 0; off < len; off += kHugePageStride) {
            acc_sink ^= ptr[off];
        }
        warmed_bytes += len;
    }
    (void) acc_sink;
    return warmed_bytes;
}

bool pin_process_to_physical_cores(const std::vector<int> & core_ids) noexcept {
    if (core_ids.empty()) {
        return false;
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int id : core_ids) {
        if (id >= 0 && id < CPU_SETSIZE) {
            CPU_SET(id, &mask);
        }
    }
    return ::sched_setaffinity(0, sizeof(cpu_set_t), &mask) == 0;
}

NVMeSlidingPrefetcher::~NVMeSlidingPrefetcher() {
    stop();
}

void NVMeSlidingPrefetcher::start(const std::string & gguf_path, size_t window_bytes) {
    stop();
    running_.store(true, std::memory_order_release);
    worker_ = std::thread(&NVMeSlidingPrefetcher::worker_loop, this, gguf_path, window_bytes);
}

void NVMeSlidingPrefetcher::notify_forward_pass() noexcept {
    pass_epoch_.fetch_add(1, std::memory_order_relaxed);
}

void NVMeSlidingPrefetcher::stop() noexcept {
    if (running_.exchange(false, std::memory_order_acq_rel)) {
        if (worker_.joinable()) {
            worker_.join();
        }
    }
}

void NVMeSlidingPrefetcher::worker_loop(std::string path, size_t window_bytes) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return;
    }

    const off_t file_size = st.st_size;
    ::posix_fadvise(fd, 0, file_size, POSIX_FADV_SEQUENTIAL);

    uint64_t last_seen_epoch = 0;
    off_t    cursor          = 0;

    while (running_.load(std::memory_order_acquire)) {
        uint64_t cur_epoch = pass_epoch_.load(std::memory_order_relaxed);
        if (cur_epoch == last_seen_epoch) {
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            continue;
        }
        last_seen_epoch = cur_epoch;

        // Prefetch ahead window into NVMe read queue while evicting trailing window
        off_t len = static_cast<off_t>(window_bytes);
        if (cursor + len > file_size) {
            len = file_size - cursor;
        }
        if (len > 0) {
            ::posix_fadvise(fd, cursor, len, POSIX_FADV_WILLNEED);
        }

        if (cursor >= static_cast<off_t>(window_bytes * 2)) {
            off_t evict_off = cursor - static_cast<off_t>(window_bytes * 2);
            ::posix_fadvise(fd, evict_off, static_cast<off_t>(window_bytes), POSIX_FADV_DONTNEED);
        }

        cursor += static_cast<off_t>(window_bytes);
        if (cursor >= file_size) {
            cursor = 0;
        }
    }

    ::close(fd);
}

} // namespace betterollama
