#pragma once

#include <Metal/Metal.hpp>
#include <algorithm>
#include <array>
#include <stdexcept>

template <typename Encode>
double median_dispatch_seconds(MTL::CommandQueue* queue, Encode encode) {
    constexpr int dispatches = 100;
    std::array<double, 21> samples;

    auto run_batch = [&]() {
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto command = queue->commandBuffer();
        auto encoder = command->computeCommandEncoder();
        encode(encoder, dispatches);
        encoder->endEncoding();
        command->commit();
        command->waitUntilCompleted();
        if (auto error = command->error()) {
            throw std::runtime_error(error->localizedDescription()->utf8String());
        }
        double elapsed = command->GPUEndTime() - command->GPUStartTime();
        if (elapsed <= 0) {
            throw std::runtime_error("Invalid Metal GPU timestamps");
        }
        return elapsed / dispatches;
    };

    run_batch();  // Warm up.
    for (auto& sample : samples) {
        sample = run_batch();
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
