#include <cstdio>

#include "benchmark.hpp"
#include "runtime/context.hpp"

template <typename T>
void bench_swiglu(const MetalContext& ctx, const char* name) {
    auto pipeline = ctx.create_pipeline(name);
    for (int n : {4096, 65536, 1048576, 16777216}) {
        const auto bytes = n * sizeof(T);
        auto x_buffer = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
        auto gate_buffer = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
        auto out = NS::TransferPtr(ctx.device->newBuffer(bytes, MTL::ResourceStorageModeShared));
        auto x = static_cast<T*>(x_buffer->contents());
        auto gate = static_cast<T*>(gate_buffer->contents());
        for (int i = 0; i < n; ++i) {
            x[i] = (i % 17 - 8) * 0.25f;
            gate[i] = (i % 1025 - 512) / 64.0f;
        }

        auto encode = [&](MTL::ComputeCommandEncoder* encoder, int dispatches) {
            encoder->setComputePipelineState(pipeline.get());
            encoder->setBuffer(x_buffer.get(), 0, 0);
            encoder->setBuffer(gate_buffer.get(), 0, 1);
            encoder->setBuffer(out.get(), 0, 2);
            for (int i = 0; i < dispatches; ++i) {
                encoder->dispatchThreads(MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
            }
        };
        const double seconds = median_dispatch_seconds(ctx.queue.get(), encode);
        const double bandwidth = 3.0 * bytes / seconds / 1e9;
        std::printf("%-14s %10d %12.3f %16.2f\n", name, n, seconds * 1e6, bandwidth);
    }
}

int main() {
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MetalContext ctx;
    std::printf("%-14s %10s %12s %16s\n", "Kernel", "Elements", "Median (us)", "Effective GB/s");
    bench_swiglu<float>(ctx, "swiglu_f32");
    bench_swiglu<_Float16>(ctx, "swiglu_f16");
    bench_swiglu<__bf16>(ctx, "swiglu_bf16");
}
