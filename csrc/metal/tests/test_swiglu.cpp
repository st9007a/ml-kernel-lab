#include <Metal/Metal.hpp>
#include <cmath>
#include <cstdio>

#include "runtime/context.hpp"

int main() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    MetalContext ctx;
    auto pipeline = ctx.create_pipeline("swiglu");

    constexpr int n = 1025;
    constexpr auto bytes = n * sizeof(float);
    auto x_buffer = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto gate_buffer = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto out = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    auto x = static_cast<float*>(x_buffer->contents());
    auto gate = static_cast<float*>(gate_buffer->contents());
    auto result = static_cast<float*>(out->contents());
    for (int i = 0; i < n; ++i) {
        x[i] = (i % 17 - 8) * 0.25f;
        gate[i] = (i - 512) / 64.0f;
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
    if (command->error()) {
        std::fprintf(stderr, "%s\n", command->error()->localizedDescription()->utf8String());
        return 1;
    }

    for (int i = 0; i < n; ++i) {
        double g = gate[i];
        double expected = x[i] * g / (1.0 + std::exp(-g));
        if (!std::isfinite(result[i]) || std::abs(result[i] - expected) > 1e-6 + 1e-5 * std::abs(expected)) {
            std::fprintf(stderr, "out[%d]: expected %.9g, got %.9g\n", i, expected, result[i]);
            return 1;
        }
    }
    return 0;
}
