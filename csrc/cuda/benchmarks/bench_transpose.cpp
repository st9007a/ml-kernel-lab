#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "kernel/kernel.hpp"

constexpr int WARMUP = 10;
constexpr int BATCHES = 5;
constexpr int ITERS = 20;

constexpr std::pair<TransposeMode, const char*> MODES[] = {
    {TransposeMode::Copy, "copy"},
    {TransposeMode::Naive, "naive"},
    {TransposeMode::Reverse, "reverse"},
    {TransposeMode::Tile32, "tile32"},
    {TransposeMode::Tile33, "tile33"},
};

#define CUDA_CHECK(call) do { \
    cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::cerr << #call << ": " << cudaGetErrorString(status) << "\n"; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

template <typename T>
double benchmark(const T* dx, T* dy, int rows, int cols, TransposeMode mode) {
    for (int i = 0; i < WARMUP; ++i) launch_transpose(dx, dy, rows, cols, mode);
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> samples;
    for (int b = 0; b < BATCHES; ++b) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int i = 0; i < ITERS; ++i) launch_transpose(dx, dy, rows, cols, mode);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(stop));
        float total_ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        samples.push_back(double(total_ms) / ITERS);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename T>
void run_case(int rows, int cols, const char* dtype) {
    size_t n = size_t(rows) * cols;
    size_t bytes = n * sizeof(T);
    std::vector<T> input(n);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (auto& v : input) v = static_cast<T>(uniform(rng));

    T *dx = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dy, bytes));
    CUDA_CHECK(cudaMemcpy(dx, input.data(), bytes, cudaMemcpyHostToDevice));

    std::cout << "\n" << rows << " x " << cols << " " << dtype
              << " | input+output=" << std::fixed << std::setprecision(2)
              << 2.0 * bytes / (1024.0*1024.0) << " MiB\n";
    std::cout << std::setw(10) << "kernel" << std::setw(15) << "median us"
              << std::setw(17) << "effective GB/s" << std::setw(14) << "% of copy"
              << std::setw(14) << "vs naive" << '\n';
    double copy_ms = 0, naive_ms = 0;
    for (auto [mode, name] : MODES) {
        double ms = benchmark(dx, dy, rows, cols, mode);
        if (mode == TransposeMode::Copy) copy_ms = ms;
        if (mode == TransposeMode::Naive) naive_ms = ms;
        // 2 * bytes / seconds / 1e9, with time expressed in ms.
        double gbps = 2.0 * bytes / (ms * 1e6);
        std::cout << std::setw(10) << name
                  << std::setw(15) << std::setprecision(3) << ms * 1000.0
                  << std::setw(17) << std::setprecision(2) << gbps;
        if (copy_ms > 0) std::cout << std::setw(14) << 100.0 * copy_ms / ms;
        else std::cout << std::setw(14) << "-";
        if (naive_ms > 0) std::cout << std::setw(14) << naive_ms / ms;
        else std::cout << std::setw(14) << "-";
        std::cout << '\n';
    }
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
}

int main() {
    try {
        CUDA_CHECK(cudaSetDevice(0));
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
        std::cout << "GPU: " << props.name << " | CC " << props.major << "." << props.minor
                  << " | L2 " << props.l2CacheSize / (1024.0*1024.0) << " MiB"
                  << " | VRAM " << props.totalGlobalMem / (1024.0*1024.0*1024.0) << " GiB\n";
        std::cout << WARMUP << " warmups; median of " << BATCHES << " batches x " << ITERS << " launches.\n";
        constexpr std::pair<int, int> shapes[] = {
            {37, 65}, {32, 4096}, {4096, 32}, {2048, 4096}, {4096, 8192},
        };
        for (auto [rows, cols] : shapes) {
            run_case<float>(rows, cols, "FP32");
            run_case<half>(rows, cols, "FP16");
            run_case<__nv_bfloat16>(rows, cols, "BF16");
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
