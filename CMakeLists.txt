cmake_minimum_required(VERSION 3.24)

project(ml_kernel_lab_native LANGUAGES CXX)

option(ENABLE_CUDA "Build CUDA targets" OFF)
option(ENABLE_METAL "Build Metal targets" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    add_executable(show_gpu_info csrc/tools/show_gpu_info.cu)
    add_subdirectory(csrc/cuda)
    target_compile_features(show_gpu_info PRIVATE cxx_std_17 cuda_std_17)
endif()

if(ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "Metal requires an Apple platform")
    endif()

    include(CTest)
    add_subdirectory(csrc/metal)
endif()
