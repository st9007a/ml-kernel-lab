find_package(CUDAToolkit REQUIRED)

add_library(cuda_kernels STATIC kernel/transpose.cu)
target_include_directories(cuda_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cuda_kernels PUBLIC CUDA::cudart)

add_executable(bench_transpose EXCLUDE_FROM_ALL benchmarks/bench_transpose.cpp)
target_link_libraries(bench_transpose PRIVATE cuda_kernels)

if(BUILD_TESTING)
    add_executable(cuda_tests tests/test_transpose.cpp)
    target_link_libraries(cuda_tests PRIVATE cuda_kernels GTest::gtest_main)
    gtest_discover_tests(cuda_tests)
endif()
