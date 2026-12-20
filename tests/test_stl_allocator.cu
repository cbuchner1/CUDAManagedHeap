// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/stl_allocator.hpp>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <vector>

namespace
{
  __global__ void addOne(int* data, std::size_t count)
  {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(index < count)
      data[index] += 1;
  }

  class StlAllocatorTest : public ::testing::Test
  {
  protected:
    void SetUp() override
    {
      if(!cu_managed::host::available())
        GTEST_SKIP() << "no CUDA device with managed memory";
      cu_managed::host::initHeap(8U * 1024U * 1024U);
    }

    void TearDown() override
    {
      if(cu_managed::host::heapInitialized())
        cu_managed::host::destroyHeap();
    }
  };
}

TEST_F(StlAllocatorTest, ManagedVectorIsDeviceAccessible)
{
  {
    std::vector<int, cu_managed::stl_allocator<int>> values(16);
    for(int i = 0; i < 16; ++i)
      values[static_cast<std::size_t>(i)] = i;

    addOne<<<1, 16>>>(values.data(), values.size());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    for(int i = 0; i < 16; ++i)
      EXPECT_EQ(values[static_cast<std::size_t>(i)], i + 1);
  }
}
