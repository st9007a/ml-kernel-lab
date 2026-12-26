add_library(cuda_kernels STATIC kernel/transpose.cu)
target_include_directories(cuda_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
