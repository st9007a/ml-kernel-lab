#include <metal_stdlib>

using namespace metal;


kernel void swiglu(
    device const float* x    [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out        [[buffer(2)]],
    uint idx                 [[thread_position_in_grid]]
) {
    float g = gate[idx];
    float silu = g * (1.0f / (1.0f + exp(-g)));
    out[idx] = silu * x[idx];
}
