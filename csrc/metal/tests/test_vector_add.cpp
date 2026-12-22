#include <Metal/Metal.hpp>
#include <cstdio>

#include "runtime/context.hpp"

int main() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    MetalContext ctx;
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
    if (command->error()) {
        std::fprintf(stderr, "%s\n", command->error()->localizedDescription()->utf8String());
        return 1;
    }

    for (int i = 0; i < n; ++i) {
        float expected = x[i] + y[i];
        if (result[i] != expected) {
            std::fprintf(stderr, "out[%d]: expected %f, got %f\n", i, expected, result[i]);
            return 1;
        }
    }
    return 0;
}
