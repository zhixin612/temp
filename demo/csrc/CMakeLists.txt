cmake_minimum_required(VERSION 3.26 FATAL_ERROR)
project(demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

set(LIBTORCH_ROOT "/root/workspace/libs/libtorch")
if(EXISTS "${LIBTORCH_ROOT}")
    list(APPEND CMAKE_PREFIX_PATH "${LIBTORCH_ROOT}")
    find_package(Torch QUIET)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(server memory_manager.cpp memory_manager_main.cpp)

set(ZMQ_ROOT "/root/workspace/libs/zeromq/usr")
set(ZMQ_INCLUDE_DIR "${ZMQ_ROOT}/include")
set(ZMQ_LIB_DIR "${ZMQ_ROOT}/lib/x86_64-linux-gnu")

if(EXISTS "${ZMQ_INCLUDE_DIR}/zmq.hpp" AND EXISTS "${ZMQ_LIB_DIR}/libzmq.so")
    target_include_directories(server PRIVATE "${ZMQ_INCLUDE_DIR}")
    target_link_libraries(server PRIVATE
        CUDA::cuda_driver
        CUDA::cudart
        "${ZMQ_LIB_DIR}/libzmq.so"
        "${ZMQ_LIB_DIR}/libnorm.so.1"
        "${ZMQ_LIB_DIR}/libpgm-5.3.so.0"
        rt
    )
    set_target_properties(server PROPERTIES BUILD_RPATH "${ZMQ_LIB_DIR}")
else()
    target_link_libraries(server PRIVATE CUDA::cuda_driver CUDA::cudart zmq rt)
endif()
# target_link_libraries(client PRIVATE "${TORCH_LIBRARIES}" CUDA::cuda_driver)
