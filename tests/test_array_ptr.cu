// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <thread>

namespace
{
  using IntArray = cu_managed::managed_shared_ptr<int[]>;
  using IntWeakArray = cu_managed::managed_weak_ptr<int[]>;

  struct Tracked
  {
    __host__ __device__ Tracked() : value(0), destroyed(nullptr) {}
    __host__ __device__ ~Tracked()
    {
      if(destroyed)
      {
#if defined(__CUDA_ARCH__)
        atomicAdd(destroyed, 1);
#else
        ++*destroyed;
#endif
      }
    }

    int value;
    int* destroyed;
  };

  struct DeviceTracked
  {
    int value;
    int* destroyed;

    __host__ __device__ DeviceTracked() : value(0), destroyed(nullptr) {}
    __host__ __device__ ~DeviceTracked()
    {
#if defined(__CUDA_ARCH__)
      if(destroyed)
        atomicAdd(destroyed, 1);
#endif
    }
  };

  __global__ void deviceArrayWeak(int* destroyed, int* out)
  {
    auto array = cu_managed::make_managed_shared<DeviceTracked[]>(3);
    for(int i = 0; i < 3; ++i)
      array[i].destroyed = destroyed;
    cu_managed::managed_weak_ptr<DeviceTracked[]> weak = array;
    out[0] = static_cast<int>(weak.use_count());
    array.reset();
    out[1] = weak.expired() ? 1 : 0;
    auto locked = weak.lock();
    out[2] = locked ? 1 : 0;
  }

  __global__ void retainArrayLoop(IntArray* slot, int iterations)
  {
    int sum = 0;
    for(int i = 0; i < iterations; ++i)
    {
      IntArray local = *slot;
      sum += local[0];
    }
    if(sum == -1)
      *slot = IntArray();
  }

  __global__ void readArray(IntArray* slot, int* out)
  {
    IntArray local = *slot;
    out[0] = local[0];
    out[1] = local[2];
    out[2] = static_cast<int>(local.size());
  }

  __global__ void createArray(IntArray* slot)
  {
    *slot = cu_managed::make_managed_shared<int[]>(3);
    (*slot)[0] = 41;
    (*slot)[1] = 42;
    (*slot)[2] = 43;
  }

  class ArrayPtrTest : public ::testing::Test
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

TEST_F(ArrayPtrTest, HostArrayAndWeak)
{
  auto array = cu_managed::make_managed_shared<int[]>(4);
  EXPECT_EQ(array.size(), 4u);
  for(std::size_t i = 0; i < array.size(); ++i)
    array[i] = static_cast<int>(i + 10);

  auto copy = array;
  EXPECT_EQ(array.use_count(), 2u);
  IntWeakArray weak = array;
  {
    auto locked = weak.lock();
    ASSERT_TRUE(locked);
    EXPECT_EQ(locked.size(), 4u);
    EXPECT_EQ(locked[3], 13);
  }

  copy.reset();
  array.reset();
  EXPECT_TRUE(weak.expired());
  EXPECT_FALSE(weak.lock());
}

TEST_F(ArrayPtrTest, DeviceReadsAndCreatesArray)
{
  auto array = cu_managed::make_managed_shared<int[]>(3);
  array[0] = 11;
  array[1] = 12;
  array[2] = 13;

  IntArray* slot = static_cast<IntArray*>(
      cu_managed::host::allocate(sizeof(IntArray)));
  ASSERT_NE(slot, nullptr);
  ::new (static_cast<void*>(slot)) IntArray(array);

  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 3 * sizeof(int)),
            cudaSuccess);
  readArray<<<1, 1>>>(slot, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 11);
  EXPECT_EQ(out[1], 13);
  EXPECT_EQ(out[2], 3);

  slot->reset();
  createArray<<<1, 1>>>(slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_TRUE(*slot);
  EXPECT_EQ((*slot).size(), 3u);
  EXPECT_EQ((*slot)[0], 41);
  EXPECT_EQ((*slot)[1], 42);
  EXPECT_EQ((*slot)[2], 43);

  slot->reset();
  slot->~IntArray();
  cu_managed::host::deallocate(slot);
  cudaFree(out);
}

TEST_F(ArrayPtrTest, NonTrivialElementsAndRefcount)
{
  int destroyed = 0;
  auto array = cu_managed::make_managed_shared<Tracked[]>(3);
  for(std::size_t i = 0; i < array.size(); ++i)
  {
    array[i].value = static_cast<int>(i);
    array[i].destroyed = &destroyed;
  }

  auto copy = array;
  EXPECT_EQ(array.use_count(), 2u);
  copy.reset();
  EXPECT_EQ(destroyed, 0);
  array.reset();
  EXPECT_EQ(destroyed, 3);
}

TEST_F(ArrayPtrTest, ConcurrentHostDeviceRetainRelease)
{
  int concurrent = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&concurrent,
                                   cudaDevAttrConcurrentManagedAccess, 0),
            cudaSuccess);
  if(!concurrent)
    GTEST_SKIP() << "concurrent managed access is not supported";

  auto array = cu_managed::make_managed_shared<int[]>(2);
  array[0] = 7;
  array[1] = 8;

  IntArray* slot = static_cast<IntArray*>(
      cu_managed::host::allocate(sizeof(IntArray)));
  ASSERT_NE(slot, nullptr);
  ::new (static_cast<void*>(slot)) IntArray(array);

  constexpr int iterations = 5000;
  std::thread host([slot]() {
    int sum = 0;
    for(int i = 0; i < iterations; ++i)
    {
      IntArray local = *slot;
      sum += local[0];
    }
    if(sum == -1)
      (void)0;
  });
  retainArrayLoop<<<1, 1>>>(slot, iterations);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  host.join();
  EXPECT_EQ(array.use_count(), 2u);

  slot->~IntArray();
  cu_managed::host::deallocate(slot);
}

TEST_F(ArrayPtrTest, DeviceLastReleaseAndWeakArray)
{
  int* destroyed = nullptr;
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&destroyed), sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 3 * sizeof(int)),
            cudaSuccess);
  *destroyed = 0;

  deviceArrayWeak<<<1, 1>>>(destroyed, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 1);
  EXPECT_EQ(out[2], 0);
  EXPECT_EQ(*destroyed, 3);

  cudaFree(destroyed);
  cudaFree(out);
}
