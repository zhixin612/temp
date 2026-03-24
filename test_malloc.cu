#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cuda_runtime.h>

int main() {
    // 1. 预热：强制初始化 CUDA 上下文，排除首次初始化的巨大干扰
    cudaFree(0);

    const int num_iters = 35; // 和你之前的日志行数对齐
    size_t alloc_size = 1000ULL * 2 * 1024 * 1024; // 512 MB
    std::vector<long long> times;

    printf("Start testing cudaMalloc 512MB for %d iterations...\n", num_iters);
    printf("--------------------------------------------------\n");

    for (int i = 0; i < num_iters; ++i) {
        void* d_ptr = nullptr;

        auto t0 = std::chrono::steady_clock::now();
        
        cudaError_t err = cudaMalloc(&d_ptr, alloc_size);
        if (err != cudaSuccess) {
            std::cerr << "cudaMalloc failed at iter " << i << "!" << std::endl;
            break;
        }
        
        // 确保 GPU 端操作完成
        cudaDeviceSynchronize(); 

        auto t1 = std::chrono::steady_clock::now();

        auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        times.push_back(elapsed_us);
        
        // 打印单次耗时，对齐你的日志格式
        printf("cudaMalloc [us] | Iter: %2d | Time: %lld\n", i, elapsed_us);

        // 测试完单次分配后释放，保证每次环境一致，且不 OOM
        cudaFree(d_ptr);
    }

    // 2. 统计打印
    long long max_time = *std::max_element(times.begin(), times.end());
    long long min_time = *std::min_element(times.begin(), times.end());
    long long sum_time = std::accumulate(times.begin(), times.end(), 0LL);
    double avg_time = static_cast<double>(sum_time) / times.size();

    printf("--------------------------------------------------\n");
    printf("Summary [us]: Min = %lld, Max = %lld, Avg = %.2f\n", min_time, max_time, avg_time);

    return 0;
}