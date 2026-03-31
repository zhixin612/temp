#include "include/memory_manager.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>

namespace {

std::atomic<bool> keep_running{true};

void signal_handler(int) {
    keep_running.store(false);
}

} // namespace

int main(int argc, char* argv[]) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    MemoryManagerLaunchConfig config;

    if (argc > 1) {
        try {
            config.device_id = std::stoi(argv[1]);
        } catch (const std::exception&) {
            std::cerr << "[Warning] Invalid device ID argument: " << argv[1]
                      << ". Using default device 0.\n";
            config.device_id = 0;
        }
    }

    if (argc > 2) {
        try {
            config.memory_usage = std::stod(argv[2]);
        } catch (const std::exception&) {
            std::cerr << "[Warning] Invalid memory usage: " << argv[2]
                      << ". Using default 0.95.\n";
            config.memory_usage = 0.95;
        }
    }

    if (argc > 3) {
        try {
            config.page_size = static_cast<size_t>(std::stoull(argv[3]));
        } catch (const std::exception&) {
            std::cerr << "[Warning] Invalid page size: " << argv[3]
                      << ". Using default 2MB.\n";
            config.page_size = 2 * 1024 * 1024;
        }
    }

    try {
        ManagedMemoryManager manager(config);
        while (keep_running.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        std::cout << "\n[Info] Shutting down memory manager...\n";
    } catch (const std::exception& e) {
        std::cerr << "[Fatal Error] Manager crashed: " << e.what() << "\n";
        return -1;
    }

    return 0;
}
