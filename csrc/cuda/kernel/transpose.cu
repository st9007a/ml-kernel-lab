#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "kernel/kernel.hpp"
#include "kernel/mode.hpp"

constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;
constexpr int THREADS = TILE * BLOCK_ROWS;
constexpr int ITEMS = TILE / BLOCK_ROWS;

template<typename T>
__global__ void copy_kernel(const T* __restrict__ x, T* __restrict__ y, size_t n) {
    size_t base = size_t(blockIdx.x) * (THREADS * ITEMS) + threadIdx.x;
    #pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        size_t i = base + size_t(j) * THREADS;
        if (i < n) y[i] = x[i];
    }
}

template <typename T>
__global__ void transpose_naive(const T* __restrict__ x, T* __restrict__ y,
                                int rows, int cols) {
    int c = blockIdx.x * TILE + threadIdx.x;
    int r0 = blockIdx.y * TILE + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int r = r0 + j;
        if (r < rows && c < cols)
            y[size_t(c) * rows + r] = x[size_t(r) * cols + c];
    }
}

template <typename T>
__global__ void transpose_reverse(const T* __restrict__ x, T* __restrict__ y,
                                  int rows, int cols) {
    int r = blockIdx.x * TILE + threadIdx.x;
    int c0 = blockIdx.y * TILE + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int c = c0 + j;
        if (r < rows && c < cols)
            y[size_t(c) * rows + r] = x[size_t(r) * cols + c];
    }
}

template <typename T, int PAD>
__global__ void transpose_tiled(const T* __restrict__ x, T* __restrict__ y,
                                int rows, int cols) {

    __shared__ T tile[TILE][TILE + PAD];
    int c = blockIdx.x * TILE + threadIdx.x;
    int r0 = blockIdx.y * TILE + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int r = r0 + j;
        if (r < rows && c < cols)
            tile[threadIdx.y + j][threadIdx.x] = x[size_t(r) * cols + c];
    }

    __syncthreads();

    int out_c = blockIdx.y * TILE + threadIdx.x;
    int out_r0 = blockIdx.x * TILE + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int out_r = out_r0 + j;
        if (out_r < cols && out_c < rows)
            y[size_t(out_r) * rows + out_c] = tile[threadIdx.x][threadIdx.y + j];
    }
}

template<typename T>
void launch_transpose(const T* x, T* y, int rows, int cols, TransposeMode mode) {

    if (rows == 0 || cols == 0) {
        return;
    }

    size_t n = size_t(rows) * cols;
    dim3 threads(TILE, BLOCK_ROWS);
    dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    switch (mode) {
        case TransposeMode::Copy:
            copy_kernel<<<unsigned((n + THREADS*ITEMS - 1) / (THREADS*ITEMS)), THREADS>>>(x, y, n);
            break;
        case TransposeMode::Naive:
            transpose_naive<<<grid, threads>>>(x, y, rows, cols);
            break;
        case TransposeMode::Reverse: {
            dim3 rgrid((rows + TILE - 1) / TILE, (cols + TILE - 1) / TILE);
            transpose_reverse<<<rgrid, threads>>>(x, y, rows, cols);
            break;
        }
        case TransposeMode::Tile32:
            transpose_tiled<T, 0><<<grid, threads>>>(x, y, rows, cols);
            break;
        case TransposeMode::Tile33:
            transpose_tiled<T, 1><<<grid, threads>>>(x, y, rows, cols);
            break;
    }
}

template void launch_transpose<float>(const float*, float*, int, int, TransposeMode);
template void launch_transpose<half>(const half*, half*, int, int, TransposeMode);
template void launch_transpose<__nv_bfloat16>(const __nv_bfloat16*, __nv_bfloat16*, int, int, TransposeMode);
