#include <stdexcept>
#include <Metal/Metal.hpp>

#include "runtime/context.hpp"


MetalContext::MetalContext() {
    device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    if (!device) {
        throw std::runtime_error("No Metal device available");
    }

    queue = NS::TransferPtr(device->newCommandQueue());
    if (!queue) {
        throw std::runtime_error("Failed to create command queue");
    }

    NS::Error* error = nullptr;
    auto path = NS::String::string(METAL_LIBRARY_PATH, NS::UTF8StringEncoding);
    library = NS::TransferPtr(device->newLibrary(path, &error));

    if (!library) {
        throw std::runtime_error(
            error->localizedDescription()->utf8String()
        );
    }
}

NS::SharedPtr<MTL::ComputePipelineState> MetalContext::create_pipeline(const char* name) const {
    NS::Error* error = nullptr;
    auto funcname = NS::String::string(name, NS::UTF8StringEncoding);
    auto function = NS::TransferPtr(library->newFunction(funcname));
    if (!function) {
        throw std::runtime_error("Missing kernel");
    }
    auto pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
    if (!pipeline) {
        throw std::runtime_error(
            error->localizedDescription()->utf8String()
        );
    }
    return pipeline;
}
