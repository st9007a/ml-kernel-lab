#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <memory>
#include <utility>
#include <vector>

#include "kernel/kernel.hpp"

template <typename T>
void check_transpose(int rows, int cols) {
    SCOPED_TRACE(testing::Message() << rows << " x " << cols);
    const size_t n = size_t(rows) * cols;
    const size_t bytes = n * sizeof(T);
    std::vector<T> input(n), output(n);
    for (size_t i = 0; i < n; ++i) {
        input[i] = T(float(i % 251));
    }

    T* dx = nullptr;
    T* dy = nullptr;
    ASSERT_EQ(cudaMalloc(&dx, bytes), cudaSuccess);
    std::unique_ptr<T, decltype(&cudaFree)> x(dx, cudaFree);
    ASSERT_EQ(cudaMalloc(&dy, bytes), cudaSuccess);
    std::unique_ptr<T, decltype(&cudaFree)> y(dy, cudaFree);
    ASSERT_EQ(cudaMemcpy(dx, input.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

    for (auto mode : {TransposeMode::Copy, TransposeMode::Naive, TransposeMode::Reverse,
                      TransposeMode::Tile32, TransposeMode::Tile33}) {
        SCOPED_TRACE(testing::Message() << "mode: " << static_cast<int>(mode));
        ASSERT_EQ(cudaMemset(dy, 0xff, bytes), cudaSuccess);
        launch_transpose(dx, dy, rows, cols, mode);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(output.data(), dy, bytes, cudaMemcpyDeviceToHost), cudaSuccess);

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const int src = r * cols + c;
                const int dst = mode == TransposeMode::Copy ? src : c * rows + r;
                ASSERT_EQ(float(output[dst]), float(input[src])) << "row: " << r << ", col: " << c;
            }
        }
    }
}

template <typename T>
class TransposeTest : public testing::Test {};

using DTypes = testing::Types<float, half, __nv_bfloat16>;
TYPED_TEST_SUITE(TransposeTest, DTypes);

TYPED_TEST(TransposeTest, MatchesCPU) {
    constexpr std::pair<int, int> shapes[] = {
        {32, 32}, {64, 128}, {128, 64}, {31, 33}, {37, 65}, {257, 513}, {1, 1024}, {1024, 1},
    };
    for (auto [rows, cols] : shapes) {
        check_transpose<TypeParam>(rows, cols);
    }
}
