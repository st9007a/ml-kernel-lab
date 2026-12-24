#include <metal_stdlib>

using namespace metal;

template <typename T>
kernel void swiglu(
    device const T* x    [[buffer(0)]],
    device const T* gate [[buffer(1)]],
    device T* out        [[buffer(2)]],
    uint idx             [[thread_position_in_grid]]
) {
    float g = gate[idx];
    float silu = g * (1.0f / (1.0f + exp(-g)));
    out[idx] = T(silu * float(x[idx]));
}

template [[host_name("swiglu_f32")]]
kernel void swiglu<float>(device const float*, device const float*, device float*, uint idx);

template [[host_name("swiglu_f16")]]
kernel void swiglu<half>(device const half*, device const half*, device half*, uint idx);

template [[host_name("swiglu_bf16")]]
kernel void swiglu<bfloat>(device const bfloat*, device const bfloat*, device bfloat*, uint idx);
