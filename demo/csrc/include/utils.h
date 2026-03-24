#ifndef UTILS_H
#define UTILS_H

#include <iostream>
#include <cstdio>  // 必需，为了 printf/fprintf
#include <cstdlib>
#include <chrono>
#include <thread>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cassert>

// 红色错误日志 (输出到 stderr)
#define LOGE(format, ...)                                                      \
  fprintf(stderr, "[ERROR] %s:%d: " format "\n", __FILE__, __LINE__,           \
          ##__VA_ARGS__);                                                      \
  fflush(stderr);

// 黄色/普通警告日志 (输出到 stderr)
#define LOGW(format, ...)                                                      \
  fprintf(stderr, "[WARN]  %s:%d: " format "\n", __FILE__, __LINE__,           \
          ##__VA_ARGS__);                                                      \
  fflush(stderr);

// 绿色/普通信息日志 (输出到 stdout) -> 替代 std::cout
#define LOGI(format, ...)                                                      \
  fprintf(stdout, "[INFO]  " format "\n", ##__VA_ARGS__);                      \
  fflush(stdout);

#define ASSERT(cond, ...)                                                      \
  {                                                                            \
    if (!(cond)) {                                                             \
      LOGE(__VA_ARGS__);                                                       \
      assert(0);                                                               \
    }                                                                          \
  }

#define WARN(cond, ...)                                                        \
  {                                                                            \
    if (!(cond)) {                                                             \
      LOGE(__VA_ARGS__);                                                       \
    }                                                                          \
  }

#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)

// ==========================================
// === 跨平台硬件退让宏 (解决 Cache Bouncing) ===
// ==========================================
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #include <immintrin.h>
    #define CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__arm__)
    #define CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
    #define CPU_PAUSE() std::this_thread::yield()
#endif

inline void cpu_idle_backoff(unsigned& idle_rounds) {
    if (idle_rounds < 64) {
        ++idle_rounds;
        CPU_PAUSE();
        return;
    }

    if (idle_rounds < 1024) {
        idle_rounds *= 2;
        if (idle_rounds > 1024) idle_rounds = 1024;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
}

inline void cpu_idle_reset(unsigned& idle_rounds) {
    idle_rounds = 1;
}

#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)

template <typename T>
void check(T result, char const *const func, const char *const file, int const line) {
    if (result) {
        fprintf(stderr, "CUDA error at %s:%d code=%d \"%s\" \n", file, line, static_cast<unsigned int>(result), func);
        fprintf(stderr, "Error string: %s\n", cudaGetErrorString(static_cast<cudaError_t>(result)));
        cudaDeviceReset();
        exit(99);
    }
}

#define DRIVER_CHECK(call) \
    do { \
        CUresult result = call; \
        if (unlikely(result != CUDA_SUCCESS)) { \
            const char* errStr; \
            cuGetErrorString(result, &errStr); \
            LOGE("Driver API Error: %s", errStr); \
            exit(1); \
        } \
    } while (0)

#endif

#define LOOP_SAFE_CALL(stmt) do { \
    CUresult _res = (stmt); \
    if (unlikely(_res == CUDA_ERROR_DEINITIALIZED)) { \
        return; /* 遇到销毁直接安全让线程退出，残局交给 OS */ \
    } \
    if (unlikely(_res != CUDA_SUCCESS)) { \
        const char* _err_name = nullptr; \
        cuGetErrorName(_res, &_err_name); \
        fprintf(stderr, "[ERROR] Background Thread Driver Error: %s\n", _err_name ? _err_name : "UNKNOWN"); \
        return; \
    } \
} while(0)

