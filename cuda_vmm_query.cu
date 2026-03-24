#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>

// Helper to check CUDA errors
#define CUDA_CHECK(x) do { if((x)!=CUDA_SUCCESS) { \
    printf("Error: %d at %s:%d\n", x, __FILE__, __LINE__); exit(1); \
    }} while(0)

size_t get_min_granularity(int device_id) {
    size_t granularity = 0;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    cuMemCreate

    // Get minimum granularity
    CUDA_CHECK(cuMemGetAllocationGranularity(
        &granularity, 
        &prop, 
        CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
    ));
    
    return granularity;
}

int main() {
    cuInit(0);
    int dev = 0;
    size_t min_gran = get_min_granularity(dev);
    std::cout << "Minimum Allocation Granularity: " << min_gran / (1024 * 1024) << " MiB" << std::endl;
    // Typically, this will return 2MiB on modern NVIDIA GPUs (e.g., A100/H100)
    return 0;
}
