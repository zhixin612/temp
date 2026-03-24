#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// ===================================================================
// Constants
// ===================================================================
constexpr size_t GIB_TO_BYTES = 1ULL << 30;
constexpr size_t MIB_TO_BYTES = 1ULL << 20;
constexpr size_t WARMUP_SIZE = 8 * MIB_TO_BYTES;
constexpr int PRECISION = 3;

// ===================================================================
// Error Handling
// ===================================================================
[[noreturn]] static void die(const std::string &msg) {
    std::cerr << "FATAL: " << msg << "\n";
    std::exit(1);
}

#define CHECK_CU(expr) check_cu_error((expr), #expr, __FILE__, __LINE__)
#define CHECK_RT(expr) check_rt_error((expr), #expr, __FILE__, __LINE__)

static void check_cu_error(CUresult result, const char *expr, const char *file, int line) {
    if (result != CUDA_SUCCESS) {
        const char *name = nullptr, *str = nullptr;
        cuGetErrorName(result, &name);
        cuGetErrorString(result, &str);
        std::cerr << "Driver API error at " << file << ":" << line << "\n"
                  << "  Expression: " << expr << "\n"
                  << "  Error: " << (name ? name : "unknown") << " - "
                  << (str ? str : "unknown") << "\n";
        std::exit(1);
    }
}

static void check_rt_error(cudaError_t result, const char *expr, const char *file, int line) {
    if (result != cudaSuccess) {
        std::cerr << "Runtime API error at " << file << ":" << line << "\n"
                  << "  Expression: " << expr << "\n"
                  << "  Error: " << cudaGetErrorString(result) << "\n";
        std::exit(1);
    }
}

// ===================================================================
// Timing Utilities
// ===================================================================
using TimePoint = std::chrono::steady_clock::time_point;

static inline double ms_between(TimePoint a, TimePoint b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ===================================================================
// CLI Configuration
// ===================================================================
struct CLI {
    std::string mode = "vmm";
    int device = 0;
    bool warmup = true;

    // VMM mode
    size_t gib = 1;
    size_t chunk_mib = 0;
    int repeats = 3;

    // Pool mode
    int pool_iters = 1000;
    size_t pool_block_mib = 8;

    // SetAcc mode
    size_t setacc_total_mib = 4096;
    size_t setacc_slice_mib = 16;
};

class CLIParser {
public:
    static CLI parse(int argc, char **argv) {
        CLI result;
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            if (arg == "--help" || arg == "-h") {
                print_help();
                std::exit(0);
            }
            if (i + 1 >= argc && arg.find('=') == std::string::npos) {
                die("Missing value for " + arg);
            }
            parse_arg(result, arg, i, argc, argv);
        }
        return result;
    }

private:
    static void parse_arg(CLI &c, const std::string &arg, int &i, int argc, char **argv) {
        auto get_value = [&]() { return std::string(argv[++i]); };

        if (arg == "--mode")
            c.mode = get_value();
        else if (arg == "--gib")
            c.gib = std::stoull(get_value());
        else if (arg == "--chunk")
            c.chunk_mib = std::stoull(get_value());
        else if (arg == "--repeats")
            c.repeats = std::stoi(get_value());
        else if (arg == "--no-warmup")
            c.warmup = false;
        else if (arg == "--iters")
            c.pool_iters = std::stoi(get_value());
        else if (arg == "--block-mib")
            c.pool_block_mib = std::stoull(get_value());
        else if (arg == "--dev")
            c.device = std::stoi(get_value());
        else
            die("Unknown argument: " + arg);
    }

    static void print_help() {
        std::cout << R"(Usage: ./memory_bench [--mode vmm|pool|setacc] [options]

Modes and options:
  --mode vmm    Virtual Memory Management benchmark
      --gib N        : VA arena size in GiB (default 1)
      --chunk M      : chunk size for map/SetAccess in MiB; 0 = single batch (default 0)
      --repeats R    : number of runs (default 3)
      --no-warmup    : disable pre-test warmup
      --dev D        : device ordinal (default 0)

  --mode pool   Async Memory Pool benchmark
      --iters I      : alloc/free iterations (default 1000)
      --block-mib B  : allocation size per op in MiB (default 8)
      --dev D        : device ordinal (default 0)

Examples:
  ./memory_bench --mode vmm --gib 1 --chunk 0 --repeats 3 --dev 0
  ./memory_bench --mode pool --iters 1000 --block-mib 8 --dev 0
)";
    }
};

// ===================================================================
// CUDA Utilities
// ===================================================================
class CUDAContext {
public:
    CUDAContext(int device_id) : device_id_(device_id), context_(nullptr) {
        CHECK_CU(cuInit(0));
        CUdevice dev;
        CHECK_CU(cuDeviceGet(&dev, device_id));
        CHECK_CU(cuDevicePrimaryCtxRetain(&context_, dev));
        CHECK_CU(cuCtxSetCurrent(context_));
    }

    ~CUDAContext() {
        if (context_) {
            cuCtxSetCurrent(nullptr);
            CUdevice dev;
            cuDeviceGet(&dev, device_id_);
            cuDevicePrimaryCtxRelease(dev);
        }
    }

private:
    int device_id_;
    CUcontext context_;
};

__global__ void noop_kernel() {}

static void legacy_warmup_driver() {
    CUdeviceptr d = 0;
    CHECK_CU(cuMemAlloc(&d, WARMUP_SIZE));
    CHECK_CU(cuMemsetD8(d, 0, WARMUP_SIZE));
    CHECK_CU(cuMemFree(d));
}

static void runtime_warmup(cudaStream_t s) {
    void *p = nullptr;
    CHECK_RT(cudaMallocAsync(&p, WARMUP_SIZE, s));
    CHECK_RT(cudaMemsetAsync(p, 0, WARMUP_SIZE, s));
    noop_kernel<<<1, 1, 0, s>>>();
    CHECK_RT(cudaFreeAsync(p, s));
    CHECK_RT(cudaStreamSynchronize(s));
}

// ===================================================================
// Size Utilities
// ===================================================================
static size_t align_up(uint64_t value, uint64_t alignment) {
    const uint64_t aligned = ((value + alignment - 1) / alignment) * alignment;
    if (aligned == 0 || aligned > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        die("Size overflow or alignment error (value=" + std::to_string(value) + ")");
    }
    return static_cast<size_t>(aligned);
}

// ===================================================================
// VMM Benchmark
// ===================================================================
void run_vmm_benchmark(const CLI &c) {
    CUDAContext ctx(c.device);

    // Device info
    CUdevice dev;
    CHECK_CU(cuDeviceGet(&dev, c.device));
    char dev_name[256] = {};
    CHECK_CU(cuDeviceGetName(dev_name, 255, dev));
    int compute_major = 0, compute_minor = 0;
    CHECK_CU(cuDeviceGetAttribute(&compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CHECK_CU(cuDeviceGetAttribute(&compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));

    std::cout << "Device       : " << c.device << " (" << dev_name
              << ", Compute " << compute_major << "." << compute_minor << ")\n"
              << "Arena        : " << c.gib << " GiB\n"
              << "Mapping mode : "
              << (c.chunk_mib == 0 ? "single batch" : "chunks of " + std::to_string(c.chunk_mib) + " MiB") << "\n"
              << "Repeats      : " << c.repeats << "\n"
              << "Warmup       : " << (c.warmup ? "enabled" : "disabled") << "\n\n";

    // Allocation properties
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = c.device;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;

    size_t granularity = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));

    const size_t total_bytes = align_up(static_cast<uint64_t>(c.gib) * GIB_TO_BYTES, granularity);
    size_t chunk_bytes = total_bytes;

    if (c.chunk_mib != 0) {
        const uint64_t chunk_u64 = static_cast<uint64_t>(c.chunk_mib) * MIB_TO_BYTES;
        chunk_bytes = align_up(chunk_u64, granularity);
        if (chunk_bytes > total_bytes)
            chunk_bytes = total_bytes;
    }

    // Main benchmark loop
    for (int rep = 0; rep < c.repeats; ++rep) {
        if (c.warmup)
            legacy_warmup_driver();

        // Reserve virtual address range
        CUdeviceptr base = 0;
        CHECK_CU(cuMemAddressReserve(&base, total_bytes, granularity, 0, 0));

        // Measure cuMemCreate
        auto t0 = std::chrono::steady_clock::now();
        // describes the properties of the memory to allocate, e.g. physical location
        CUmemGenericAllocationHandle handle;
        // create the chunk of memory according to 'prop' and get a handle to it
        CHECK_CU(cuMemCreate(&handle, total_bytes, &prop, 0));
        auto t1 = std::chrono::steady_clock::now();

        // Measure cuMemMap
        auto t2 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < total_bytes; off += chunk_bytes) {
            const size_t sz = std::min(chunk_bytes, total_bytes - off);
            // Map the virtual address range to the physical location described by 'handle'
            CHECK_CU(cuMemMap(base + off, sz, 0, handle, 0));
        }
        auto t3 = std::chrono::steady_clock::now();

        // Measure cuMemSetAccess
        CUmemAccessDesc acc{};
        acc.location = prop.location;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        auto t4 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < total_bytes; off += chunk_bytes) {
            const size_t sz = std::min(chunk_bytes, total_bytes - off);
            // To enable access to the mapped region, set the access permissions
            CHECK_CU(cuMemSetAccess(base + off, sz, &acc, 1));
        }
        auto t5 = std::chrono::steady_clock::now();

        // Measure cleanup
        auto t6 = std::chrono::steady_clock::now();
        for (size_t off = 0; off < total_bytes; off += chunk_bytes) {
            const size_t sz = std::min(chunk_bytes, total_bytes - off);
            CHECK_CU(cuMemUnmap(base + off, sz));
        }
        CHECK_CU(cuMemRelease(handle));
        CHECK_CU(cuMemAddressFree(base, total_bytes));
        auto t7 = std::chrono::steady_clock::now();

        std::cout << std::fixed << std::setprecision(PRECISION)
                  << "Run " << (rep + 1) << "/" << c.repeats << ":\n"
                  << "  cuMemCreate          : " << ms_between(t0, t1) << " ms\n"
                  << "  cuMemMap             : " << ms_between(t2, t3) << " ms\n"
                  << "  cuMemSetAccess       : " << ms_between(t4, t5) << " ms\n"
                  << "  Unmap + AddressFree  : " << ms_between(t6, t7) << " ms\n\n";
    }
}

// ===================================================================
// Pool Benchmark
// ===================================================================
void run_pool_benchmark(const CLI &c) {
    CHECK_RT(cudaSetDevice(c.device));

    cudaDeviceProp prop{};
    CHECK_RT(cudaGetDeviceProperties(&prop, c.device));
    std::cout << "Device : " << c.device << " (" << prop.name << ")\n";

    cudaMemPool_t pool;
    CHECK_RT(cudaDeviceGetDefaultMemPool(&pool, c.device));

    // Configure pool to never trim and allow reuse
    unsigned long long threshold = ~0ULL;
    CHECK_RT(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    int one = 1;
    CHECK_RT(cudaMemPoolSetAttribute(pool, cudaMemPoolReuseAllowOpportunistic, &one));
    CHECK_RT(cudaMemPoolSetAttribute(pool, cudaMemPoolReuseAllowInternalDependencies, &one));
    CHECK_RT(cudaMemPoolTrimTo(pool, 0));

    cudaStream_t stream;
    CHECK_RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    runtime_warmup(stream);

    const size_t block_bytes = c.pool_block_mib * MIB_TO_BYTES;
    std::vector<void *> ptrs;
    ptrs.reserve(c.pool_iters);

    // Allocate
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < c.pool_iters; ++i) {
        void *p = nullptr;
        CHECK_RT(cudaMallocAsync(&p, block_bytes, stream));
        ptrs.push_back(p);
    }
    CHECK_RT(cudaStreamSynchronize(stream));
    auto t1 = std::chrono::steady_clock::now();

    // Free
    for (void *p : ptrs)
        CHECK_RT(cudaFreeAsync(p, stream));
    CHECK_RT(cudaStreamSynchronize(stream));
    auto t2 = std::chrono::steady_clock::now();

    std::cout << std::fixed << std::setprecision(PRECISION)
              << "Allocated  " << c.pool_iters << " x " << c.pool_block_mib
              << " MiB blocks : " << ms_between(t0, t1) << " ms\n"
              << "Freed      " << c.pool_iters << " blocks        : "
              << ms_between(t1, t2) << " ms\n";

    // Simulate idle time
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    runtime_warmup(stream);

    // Post-idle alloc+free
    auto t3 = std::chrono::steady_clock::now();
    for (int i = 0; i < c.pool_iters; ++i) {
        void *p = nullptr;
        CHECK_RT(cudaMallocAsync(&p, block_bytes, stream));
        CHECK_RT(cudaFreeAsync(p, stream));
    }
    CHECK_RT(cudaStreamSynchronize(stream));
    auto t4 = std::chrono::steady_clock::now();

    std::cout << "Post-sleep alloc+free (" << c.pool_iters << " ops) : "
              << ms_between(t3, t4) << " ms\n";

    CHECK_RT(cudaStreamDestroy(stream));
}

// ===================================================================
// Main
// ===================================================================
int main(int argc, char **argv) {
    CLI cli = CLIParser::parse(argc, argv);

    cudaProfilerStart();

    try {
        if (cli.mode == "vmm") {
            run_vmm_benchmark(cli);
        } else if (cli.mode == "pool") {
            run_pool_benchmark(cli);
        } else {
            die("Unknown benchmark mode: " + cli.mode);
        }
    } catch (const std::exception &e) {
        std::cerr << "Exception: " << e.what() << "\n";
        cudaProfilerStop();
        return 1;
    }

    cudaProfilerStop();
    return 0;
}