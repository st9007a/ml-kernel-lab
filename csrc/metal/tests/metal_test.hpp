#pragma once

#include <gtest/gtest.h>

#include "runtime/context.hpp"

class MetalTest : public testing::Test {
protected:
    NS::SharedPtr<NS::AutoreleasePool> pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    MetalContext ctx;
};
