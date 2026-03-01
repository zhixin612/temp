#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cuda.h>

#define CHECK_CUDA(call) \
    do { \
        CUresult res = call; \
        if (res != CUDA_SUCCESS) { \
            const char* errStr; \
            cuGetErrorString(res, &errStr); \
            std::cerr << "CUDA 错误: " << __FILE__ << ":" << __LINE__ \
                      << " - " << (errStr ? errStr : "Unknown") << std::endl; \
            exit(1); \
        } \
    } while (0)

int main() {
    CHECK_CUDA(cuInit(0));

    CUdevice device;
    CHECK_CUDA(cuDeviceGet(&device, 0));

    char deviceName[256];
    cuDeviceGetName(deviceName, 256, device);
    std::cout << "当前测试设备: " << deviceName << std::endl;

    CUcontext context;
    CHECK_CUDA(cuCtxCreate(&context, 0, device));

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;

    const size_t PAGE_SIZE = 2ull * 1024 * 1024; // 2MB 物理页
    const size_t MAX_TEST_PAGES = 40960;         // 40960 * 2MB = 80GB
    const size_t MAX_VA_SIZE = MAX_TEST_PAGES * PAGE_SIZE;
    const int NUM_ITERATIONS = 100;              // 修改为 100 次循环测试

    // 预留 80GB 的虚拟地址空间
    CUdeviceptr d_ptr;
    CHECK_CUDA(cuMemAddressReserve(&d_ptr, MAX_VA_SIZE, 0, 0, 0));
    std::cout << "预留 80GB 虚拟地址空间成功。每种规模将循环测试 " << NUM_ITERATIONS << " 次。\n" << std::endl;

    std::vector<size_t> test_page_counts = {
        1,          // 2 MB
        10,         // 20 MB
        50,         // 100 MB
        256,        // 512 MB
        512,        // 1 GB
        2048,       // 4 GB
        5120,       // 10 GB
        10240,      // 20 GB
        20480,      // 40 GB
        40960       // 80 GB
    };

    // 打印表头，单位改为 us
    std::cout << std::string(115, '-') << "\n";
    std::cout << std::setw(8)  << "Pages" 
              << std::setw(10) << "Size" 
              << std::setw(15) << "Map Min(us)" 
              << std::setw(15) << "Map Max(us)" 
              << std::setw(15) << "Map Avg(us)" 
              << std::setw(17) << "Unmap Min(us)" 
              << std::setw(17) << "Unmap Max(us)" 
              << std::setw(17) << "Unmap Avg(us)" << "\n";
    std::cout << std::string(115, '-') << "\n";

    for (size_t pages : test_page_counts) {
        if (pages > MAX_TEST_PAGES) break;

        size_t bytes_to_map = pages * PAGE_SIZE;
        std::vector<CUmemGenericAllocationHandle> handles(pages);
        bool oom = false;

        // 真实分配物理显存句柄
        for (size_t i = 0; i < pages; ++i) {
            CUresult res = cuMemCreate(&handles[i], PAGE_SIZE, &prop, 0);
            if (res != CUDA_SUCCESS) {
                std::cerr << "\n[警告] OOM 发生于分配第 " << i + 1 << " 个页时。已分配: " 
                          << (i * 2) << " MB。跳过更高量级测试。" << std::endl;
                oom = true;
                pages = i; 
                break;
            }
        }

        if (!oom) {
            std::vector<double> map_times_us;
            std::vector<double> unmap_times_us;
            map_times_us.reserve(NUM_ITERATIONS);
            unmap_times_us.reserve(NUM_ITERATIONS);

            // 循环 100 次测试
            for (int iter = 0; iter < NUM_ITERATIONS; ++iter) {
                // --- 测试 Map ---
                CHECK_CUDA(cuCtxSynchronize());
                auto map_start = std::chrono::high_resolution_clock::now();

                for (size_t i = 0; i < pages; ++i) {
                    CHECK_CUDA(cuMemMap(d_ptr + i * PAGE_SIZE, PAGE_SIZE, 0, handles[i], 0));
                }

                CHECK_CUDA(cuCtxSynchronize());
                auto map_end = std::chrono::high_resolution_clock::now();
                // 转换为微秒 (micro)
                map_times_us.push_back(std::chrono::duration<double, std::micro>(map_end - map_start).count());

                // --- 测试 Unmap ---
                CHECK_CUDA(cuCtxSynchronize());
                auto unmap_start = std::chrono::high_resolution_clock::now();

                for (size_t i = 0; i < pages; ++i) {
                    CHECK_CUDA(cuMemUnmap(d_ptr + i * PAGE_SIZE, PAGE_SIZE));
                }

                CHECK_CUDA(cuCtxSynchronize());
                auto unmap_end = std::chrono::high_resolution_clock::now();
                // 转换为微秒 (micro)
                unmap_times_us.push_back(std::chrono::duration<double, std::micro>(unmap_end - unmap_start).count());
            }

            // 统计微秒结果
            double min_map = *std::min_element(map_times_us.begin(), map_times_us.end());
            double max_map = *std::max_element(map_times_us.begin(), map_times_us.end());
            double avg_map = std::accumulate(map_times_us.begin(), map_times_us.end(), 0.0) / NUM_ITERATIONS;

            double min_unmap = *std::min_element(unmap_times_us.begin(), unmap_times_us.end());
            double max_unmap = *std::max_element(unmap_times_us.begin(), unmap_times_us.end());
            double avg_unmap = std::accumulate(unmap_times_us.begin(), unmap_times_us.end(), 0.0) / NUM_ITERATIONS;

            // 格式化输出容量
            std::string size_str;
            if (bytes_to_map >= 1024ull * 1024 * 1024) {
                size_str = std::to_string(bytes_to_map / (1024 * 1024 * 1024)) + " GB";
            } else {
                size_str = std::to_string(bytes_to_map / (1024 * 1024)) + " MB";
            }

            std::cout << std::setw(8)  << pages 
                      << std::setw(10) << size_str 
                      << std::setw(15) << std::fixed << std::setprecision(1) << min_map 
                      << std::setw(15) << std::fixed << std::setprecision(1) << max_map 
                      << std::setw(15) << std::fixed << std::setprecision(1) << avg_map 
                      << std::setw(17) << std::fixed << std::setprecision(1) << min_unmap 
                      << std::setw(17) << std::fixed << std::setprecision(1) << max_unmap 
                      << std::setw(17) << std::fixed << std::setprecision(1) << avg_unmap << "\n";
        }

        // 清理当前规模测试分配的物理显存
        for (size_t i = 0; i < pages; ++i) {
            CHECK_CUDA(cuMemRelease(handles[i]));
        }

        if (oom) break; 
    }
    std::cout << std::string(115, '-') << "\n";

    CHECK_CUDA(cuMemAddressFree(d_ptr, MAX_VA_SIZE));
    CHECK_CUDA(cuCtxDestroy(context));

    return 0;
}
