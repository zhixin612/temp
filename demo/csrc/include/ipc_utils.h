#ifndef IPC_UTILS_H
#define IPC_UTILS_H

#include <sys/socket.h>
#include <sys/un.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>
#include <iostream>
#include <cstring>
#include <random>
#include <string>
#include <atomic>
#include <algorithm>

// --- 基础协议头 ---
enum CmdType : int {
    CMD_REGISTER = 0,
    CMD_ALLOC = 1,
    CMD_FREE = 2,
    CMD_HEARTBEAT = 3
};

struct PacketHeader {
    CmdType type;
    int count; 
};

enum class AllocMode : int {
    ID_LIST = 0, // 传输具体的 ID 列表
    BITMAP  = 1  // 传输位图
};

struct alignas(4) AllocResponse {
    AllocMode mode;
    int count;
};

namespace IpcUtils {

    // 随机地址生成
    static inline std::string generate_random_ipc_addr(const std::string& prefix = "ipc:///tmp/kvcached_") {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis(100000, 999999);
        return prefix + std::to_string(dis(gen)) + ".ipc";
    }

    static inline std::string generate_random_shm_name(const std::string& prefix = "/shm_kvcached_") {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis(100000, 999999);
        return prefix + std::to_string(dis(gen));
    }

    // --- 跨进程 SPSC 无锁环形队列 ---
    struct alignas(64) SPSCRingBuffer {
        static constexpr size_t CAPACITY = 65536; 
        static constexpr size_t MASK = CAPACITY - 1;

        alignas(64) std::atomic<size_t> head{0};
        alignas(64) std::atomic<size_t> tail{0};
        int data[CAPACITY];

        bool push(int val) {
            size_t curr_head = head.load(std::memory_order_relaxed);
            size_t curr_tail = tail.load(std::memory_order_acquire);
            if (curr_head - curr_tail >= CAPACITY) return false;
            data[curr_head & MASK] = val;
            head.store(curr_head + 1, std::memory_order_release);
            return true;
        }

        bool pop(int& val) {
            size_t curr_tail = tail.load(std::memory_order_relaxed);
            size_t curr_head = head.load(std::memory_order_acquire);
            if (curr_head == curr_tail) return false;
            val = data[curr_tail & MASK];
            tail.store(curr_tail + 1, std::memory_order_release);
            return true;
        }

        size_t push_bulk(const int* items, size_t count) {
            if (count == 0) return 0;
            size_t curr_head = head.load(std::memory_order_relaxed);
            size_t curr_tail = tail.load(std::memory_order_acquire);
            size_t free_space = CAPACITY - (curr_head - curr_tail);
            if (free_space == 0) return 0;
            
            size_t push_count = std::min(count, free_space);
            size_t head_idx = curr_head & MASK;
            size_t first_chunk = std::min(push_count, CAPACITY - head_idx);
            
            std::memcpy(data + head_idx, items, first_chunk * sizeof(int));
            if (first_chunk < push_count) {
                std::memcpy(data, items + first_chunk, (push_count - first_chunk) * sizeof(int));
            }
            head.store(curr_head + push_count, std::memory_order_release);
            return push_count;
        }

        size_t pop_bulk(int* items, size_t max_count) {
            if (max_count == 0) return 0;
            size_t curr_tail = tail.load(std::memory_order_relaxed);
            size_t curr_head = head.load(std::memory_order_acquire);
            size_t available = curr_head - curr_tail;
            if (available == 0) return 0;
            
            size_t pop_count = std::min(max_count, available);
            size_t tail_idx = curr_tail & MASK;
            size_t first_chunk = std::min(pop_count, CAPACITY - tail_idx);
            
            std::memcpy(items, data + tail_idx, first_chunk * sizeof(int));
            if (first_chunk < pop_count) {
                std::memcpy(items + first_chunk, data, (pop_count - first_chunk) * sizeof(int));
            }
            tail.store(curr_tail + pop_count, std::memory_order_release);
            return pop_count;
        }
    };

    // --- UDS 数据传输 ---
    static inline bool send_data(int sock, const void* data, size_t len) {
        size_t total_sent = 0;
        const char* ptr = static_cast<const char*>(data);
        while (total_sent < len) {
            ssize_t sent = write(sock, ptr + total_sent, len - total_sent);
            if (sent < 0) return false;
            total_sent += sent;
        }
        return true;
    }

    // 修复：函数名改为 receive_data 以匹配 worker.cu 调用
    static inline bool receive_data(int sock, void* data, size_t len) {
        size_t total_read = 0;
        char* ptr = static_cast<char*>(data);
        while (total_read < len) {
            ssize_t r = read(sock, ptr + total_read, len - total_read);
            if (r <= 0) return false;
            total_read += r;
        }
        return true;
    }

    // --- 大批量 FD 同步 ---
    static inline bool send_fds(int sock, const std::vector<int>& fds) {
        size_t sent_count = 0;
        while (sent_count < fds.size()) {
            size_t batch_size = std::min(fds.size() - sent_count, (size_t)250);
            struct msghdr msg = {0};
            char buf[CMSG_SPACE(sizeof(int) * 250)]; 
            memset(buf, 0, sizeof(buf));

            char dummy = '!';
            struct iovec io = { .iov_base = &dummy, .iov_len = 1 };
            msg.msg_iov = &io;
            msg.msg_iovlen = 1;
            msg.msg_control = buf;
            msg.msg_controllen = CMSG_LEN(sizeof(int) * batch_size);

            struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
            cmsg->cmsg_level = SOL_SOCKET;
            cmsg->cmsg_type = SCM_RIGHTS;
            cmsg->cmsg_len = CMSG_LEN(sizeof(int) * batch_size);

            std::memcpy(CMSG_DATA(cmsg), &fds[sent_count], sizeof(int) * batch_size);

            if (sendmsg(sock, &msg, 0) < 0) return false;
            sent_count += batch_size;
        }
        return true;
    }
    
    static inline std::vector<int> receive_fds(int sock, size_t expected_count) {
        std::vector<int> out_fds;
        out_fds.reserve(expected_count);
        size_t received_total = 0;

        while (received_total < expected_count) {
            size_t batch_limit = std::min((size_t)250, expected_count - received_total);
            struct msghdr msg = {0};
            char buf[CMSG_SPACE(sizeof(int) * 250)];
            char dummy;
            struct iovec io = { .iov_base = &dummy, .iov_len = 1 };
            
            msg.msg_iov = &io;
            msg.msg_iovlen = 1;
            msg.msg_control = buf;
            msg.msg_controllen = sizeof(buf);

            if (recvmsg(sock, &msg, 0) < 0) break;

            struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
            if (cmsg && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
                int *ptr = (int *)CMSG_DATA(cmsg);
                size_t num_fds = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                for (size_t i = 0; i < num_fds; ++i) {
                    out_fds.push_back(ptr[i]);
                }
                received_total += num_fds;
            } else {
                break; 
            }
        }
        return out_fds;
    }
}
#endif