#pragma once

#include "speculative_engine.hpp"

#include <atomic>
#include <string>

namespace betterollama {

class NativeHttpDaemon {
public:
    NativeHttpDaemon(
        BareMetalEngine & engine,
        std::string       host              = "127.0.0.1",
        int               port              = 11435,
        bool              auto_exit_on_idle = false);
    ~NativeHttpDaemon();

    int  run_blocking();
    void request_stop();

private:
    BareMetalEngine & engine_;
    std::string       host_;
    int               port_;
    bool              auto_exit_on_idle_ = false;
    std::atomic<bool> running_{false};
    void *            server_ptr_ = nullptr;
};

} // namespace betterollama
