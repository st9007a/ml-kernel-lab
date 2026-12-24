#include "metal_test.hpp"

TEST_F(MetalTest, VectorAdd) {
    auto pipeline = ctx.create_pipeline("vector_add");

    constexpr int n = 1025;
    constexpr auto bytes = n * sizeof(float);
    auto a = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto b = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto out = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto x = static_cast<float*>(a->contents());
    auto y = static_cast<float*>(b->contents());
    auto result = static_cast<float*>(out->contents());
    for (int i = 0; i < n; ++i) {
        x[i] = i - 512.0f;
        y[i] = (i % 7) + 0.5f;
    }

    auto command = ctx.queue->commandBuffer();
    auto encoder = command->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline.get());
    encoder->setBuffer(a.get(), 0, 0);
    encoder->setBuffer(b.get(), 0, 1);
    encoder->setBuffer(out.get(), 0, 2);
    encoder->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
    encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    ASSERT_EQ(command->error(), nullptr) << command->error()->localizedDescription()->utf8String();

    for (int i = 0; i < n; ++i) {
        ASSERT_EQ(result[i], x[i] + y[i]) << "index: " << i;
    }
}
