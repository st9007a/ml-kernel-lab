# ML Kernel Lab

## Triton Kernel

### Implemented Kernel List

* RMS Norm
* RoPE
* SwiGLU
* Masked Softmax
* Flash Attention V1
* Paged K/V Attention
* Mixture of Experts: Grouped GEMM

### Performance

See `benchmarks/triton_kernel/results`

## Metal Kernels

Requires macOS, Xcode with the Metal toolchain, CMake, and Ninja.

```sh
# Build and test
git submodule update --init third-party/metal-cpp
cmake --preset metal-debug
cmake --build --preset metal-debug
ctest --test-dir build/metal-debug --output-on-failure

# Benchmark SwiGLU
cmake --preset metal-release
cmake --build --preset metal-release --target bench_swiglu
./build/metal-release/csrc/metal/bench_swiglu
```

## Development

Install with editable mode + dev dependencies

```
pip install uv

# Install to the system
uv pip install --system --break-system-packages -e . --group dev


# Install to the venv
uv venv
uv pip install -e . --group dev
```

## TODO

* Triton
  * FA2
  * INT8 Inference
  * INT4 Inference
* CUTLASS/CuTe
  * FA3
  * FA4
* NCCL
* Harness
  * Correctness
  * Benchmark
  * Profiling
