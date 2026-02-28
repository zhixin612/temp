cmake_minimum_required(VERSION 3.26 FATAL_ERROR)
project(demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_PREFIX_PATH "/root/share/libs/libtorch")
find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(server memory_manager.cu)
# add_executable(client memory_client.cu)

target_link_libraries(server PRIVATE "${TORCH_LIBRARIES}" CUDA::cuda_driver zmq rt)
# target_link_libraries(client PRIVATE "${TORCH_LIBRARIES}" CUDA::cuda_driver)