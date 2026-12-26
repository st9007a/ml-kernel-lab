#pragma once

#include "kernel/mode.hpp"

template<typename T>
void launch_transpose(const T* x, T* y, int rows, int cols, TransposeMode mode);
