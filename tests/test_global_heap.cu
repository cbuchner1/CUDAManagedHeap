// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/global_heap.cuh>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <atomic>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
  __global__ void tryAllocateDevice(void** out, std::size_t tooLarge,
                                     int* tooLargeReturnedNull)
  {
    *out = cu_managed::try_allocate(32);
    *tooLargeReturnedNull =
        cu_managed::try_allocate(tooLarge) == nullptr ? 1 : 0;
  }

  __global__ void tryDeallocateDevice(void* ptr)
  {
    cu_managed::try_deallocate(ptr);
  }

  __global__ void deviceNamespaceAllocate(void** throwing, void** trying,
                                           int* tooLargeIsNull)
  {
    *throwing = cu_managed::device::allocate(16);
    *trying = cu_managed::device::try_allocate(16);
    *tooLargeIsNull =
        cu_managed::device::try_allocate(
            std::numeric_limits<std::size_t>::max() / 2) == nullptr ? 1 : 0;
  }

  __global__ void deviceNamespaceDeallocate(void* throwing, void* trying)
  {
    cu_managed::device::deallocate(throwing);
    cu_managed::device::try_deallocate(trying);
  }

  bool deviceAvailable()
  {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
  }

  class GlobalHeapTest : public ::testing::Test
  {
  protected:
    void SetUp() override
    {
      if(!deviceAvailable())
        GTEST_SKIP() << "no CUDA device";
    }

    void TearDown() override
    {
      if(cu_managed::detail::hostHeap != nullptr)
        cu_managed::destroyHeap();
    }
  };
}

TEST_F(GlobalHeapTest, TryAllocateWithoutHeapReturnsNull)
{
  if(cu_managed::detail::hostHeap != nullptr)
    cu_managed::destroyHeap();
  EXPECT_EQ(cu_managed::try_allocate(16), nullptr);
  cu_managed::try_deallocate(nullptr);
}

TEST_F(GlobalHeapTest, TryLayerDoesNotThrow)
{
  cu_managed::initHeap(8U * 1024U * 1024U);

  void* block = cu_managed::try_allocate(16);
  ASSERT_NE(block, nullptr);
  cu_managed::try_deallocate(block);

  EXPECT_EQ(cu_managed::try_allocate(
                std::numeric_limits<std::size_t>::max() / 2),
            nullptr);
  EXPECT_THROW(cu_managed::allocate(
                   std::numeric_limits<std::size_t>::max() / 2),
               std::bad_alloc);
}

TEST_F(GlobalHeapTest, DeviceTryLayerDoesNotTrap)
{
  cu_managed::initHeap(8U * 1024U * 1024U);

  void** out = nullptr;
  int* tooLargeReturnedNull = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(void*)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&tooLargeReturnedNull),
                              sizeof(int)), cudaSuccess);
  *out = nullptr;
  *tooLargeReturnedNull = 0;

  tryAllocateDevice<<<1, 1>>>(
      out, std::numeric_limits<std::size_t>::max() / 2, tooLargeReturnedNull);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(*out, nullptr);
  EXPECT_EQ(*tooLargeReturnedNull, 1);

  tryDeallocateDevice<<<1, 1>>>(*out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  cudaFree(out);
  cudaFree(tooLargeReturnedNull);
}

TEST_F(GlobalHeapTest, DeviceNamespaceLayer)
{
  cu_managed::initHeap(8U * 1024U * 1024U);

  void** throwing = nullptr;
  void** trying = nullptr;
  int* tooLargeIsNull = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&throwing),
                              sizeof(void*)), cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&trying),
                              sizeof(void*)), cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&tooLargeIsNull),
                              sizeof(int)), cudaSuccess);
  *throwing = nullptr;
  *trying = nullptr;
  *tooLargeIsNull = 0;

  deviceNamespaceAllocate<<<1, 1>>>(throwing, trying, tooLargeIsNull);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_NE(*throwing, nullptr);
  EXPECT_NE(*trying, nullptr);
  EXPECT_EQ(*tooLargeIsNull, 1);

  deviceNamespaceDeallocate<<<1, 1>>>(*throwing, *trying);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  cudaFree(throwing);
  cudaFree(trying);
  cudaFree(tooLargeIsNull);
}

TEST_F(GlobalHeapTest, DeviceBindingIsEnforced)
{
  cu_managed::initHeap(8U * 1024U * 1024U);
  ASSERT_GE(cu_managed::heapDevice, 0);

  const int savedDevice = cu_managed::heapDevice;
  cu_managed::heapDevice = savedDevice + 1;

  EXPECT_THROW(cu_managed::allocate(16), std::logic_error);
  EXPECT_EQ(cu_managed::try_allocate(16), nullptr);
  EXPECT_THROW(cu_managed::destroyHeap(), std::logic_error);

  cu_managed::heapDevice = savedDevice;
}

TEST_F(GlobalHeapTest, DoubleInitializationFailsLoudly)
{
  cu_managed::initHeap(8U * 1024U * 1024U);
  EXPECT_THROW(cu_managed::initHeap(8U * 1024U * 1024U), std::logic_error);
}

TEST_F(GlobalHeapTest, NestedScopeFailsLoudly)
{
  cu_managed::heap_scope outer(8U * 1024U * 1024U);
  EXPECT_THROW(cu_managed::heap_scope inner(8U * 1024U * 1024U),
               std::logic_error);
}

TEST_F(GlobalHeapTest, ConcurrentInitializationHasOneWinner)
{
  std::atomic<int> successes{0};
  std::atomic<int> rejected{0};
  std::vector<std::thread> threads;
  for(int i = 0; i < 4; ++i)
  {
    threads.emplace_back([&] {
      try
      {
        cu_managed::initHeap(8U * 1024U * 1024U);
        ++successes;
      }
      catch(const std::logic_error&)
      {
        ++rejected;
      }
    });
  }
  for(auto& thread : threads)
    thread.join();

  EXPECT_EQ(successes.load(), 1);
  EXPECT_EQ(rejected.load(), 3);
  cu_managed::destroyHeap();
}
