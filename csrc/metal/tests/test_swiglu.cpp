#include <cmath>

#include "metal_test.hpp"

class SwiGLUTest : public MetalTest, public testing::WithParamInterface<int> {
protected:
    template <typename T>
    void check(const char* name, double rtol);
};

template <typename T>
void SwiGLUTest::check(const char* name, double rtol) {
    auto pipeline = ctx.create_pipeline(name);

    const int n = GetParam();
    const auto bytes = n * sizeof(T);
    auto x_buffer = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto gate_buffer = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto out = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto x = static_cast<T*>(x_buffer->contents());
    auto gate = static_cast<T*>(gate_buffer->contents());
    auto result = static_cast<T*>(out->contents());
    for (int i = 0; i < n; ++i) {
        x[i] = (i % 17 - 8) * 0.25f;
        gate[i] = n == 1 ? -1.0f : 16.0f * i / (n - 1) - 8.0f;
        result[i] = NAN;
    }

    auto command = ctx.queue->commandBuffer();
    auto encoder = command->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline.get());
    encoder->setBuffer(x_buffer.get(), 0, 0);
    encoder->setBuffer(gate_buffer.get(), 0, 1);
    encoder->setBuffer(out.get(), 0, 2);
    encoder->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
    encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    ASSERT_EQ(command->error(), nullptr) << command->error()->localizedDescription()->utf8String();

    for (int i = 0; i < n; ++i) {
        const double g = gate[i];
        const double expected = double(x[i]) * g / (1.0 + std::exp(-g));
        ASSERT_NEAR(double(result[i]), expected, 1e-6 + rtol * std::abs(expected)) << "index: " << i;
    }
}

TEST_P(SwiGLUTest, Float32) {
    check<float>("swiglu_f32", 1e-5);
}

TEST_P(SwiGLUTest, Float16) {
    check<_Float16>("swiglu_f16", 5e-4);
}

TEST_P(SwiGLUTest, BFloat16) {
    check<__bf16>("swiglu_bf16", 4e-3);
}

INSTANTIATE_TEST_SUITE_P(Sizes, SwiGLUTest, testing::Values(1, 256, 1025));
