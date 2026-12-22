#pragma once
#include <Metal/Metal.hpp>

class MetalContext {

public:
    MetalContext();

    NS::SharedPtr<MTL::Device> device;
    NS::SharedPtr<MTL::CommandQueue> queue;
    NS::SharedPtr<MTL::Library> library;

    NS::SharedPtr<MTL::ComputePipelineState> create_pipeline(const char* name) const;
};
