// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/sync.cuh>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <thread>
#include <vector>

namespace
{
  struct LockedCounter
  {
    cu_managed::system_mutex mutex;
    int value = 0;
  };

  __global__ void try_lock_kernel(cu_managed::system_mutex* mutex, int* results)
  {
    results[0] = mutex->try_lock() ? 1 : 0;
    results[1] = mutex->try_lock() ? 1 : 0;
    if(results[0])
      mutex->unlock();
  }

  __global__ void local_mutex_kernel(int* results)
  {
    cu_managed::system_mutex mutex;
    mutex.lock();
    results[0] = 1;
    results[1] = mutex.try_lock() ? 1 : 0;
    mutex.unlock();
    results[2] = mutex.try_lock() ? 1 : 0;
    mutex.unlock();
  }

  __global__ void increment(LockedCounter* counter, int iterations)
  {
    for(int i = 0; i < iterations; ++i)
    {
      cu_managed::system_lock_guard guard(counter->mutex);
      ++counter->value;
    }
  }

  class SystemMutexTest : public ::testing::Test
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

TEST(SystemMutex, HostThreads)
{
  cu_managed::system_mutex mutex;
  int counter = 0;
  constexpr int threads = 4;
  constexpr int iterations = 1000;
  std::vector<std::thread> helpers;
  for(int t = 0; t < threads; ++t)
  {
    helpers.emplace_back([&]() {
      for(int i = 0; i < iterations; ++i)
      {
        cu_managed::system_lock_guard guard(mutex);
        ++counter;
      }
    });
  }
  for(auto& helper : helpers)
    helper.join();
  EXPECT_EQ(counter, threads * iterations);
}

TEST(SystemMutex, TryLockHost)
{
  cu_managed::system_mutex mutex;
  EXPECT_TRUE(mutex.try_lock());
  EXPECT_FALSE(mutex.try_lock());
  mutex.unlock();
  EXPECT_TRUE(mutex.try_lock());
  mutex.unlock();
}

TEST(SystemMutex, DualHostThreads)
{
  cu_managed::system_mutex first;
  cu_managed::system_mutex second;
  int counter = 0;
  constexpr int threads = 4;
  constexpr int iterations = 1000;
  std::vector<std::thread> helpers;
  for(int t = 0; t < threads; ++t)
  {
    helpers.emplace_back([&, t]() {
      for(int i = 0; i < iterations; ++i)
      {
        if(t % 2 == 0)
        {
          cu_managed::dual_system_lock guard(first, second);
          ++counter;
        }
        else
        {
          cu_managed::dual_system_lock guard(second, first);
          ++counter;
        }
      }
    });
  }
  for(auto& helper : helpers)
    helper.join();
  EXPECT_EQ(counter, threads * iterations);

  cu_managed::system_mutex same;
  {
    cu_managed::dual_system_lock guard(same, same);
    ++counter;
  }
  EXPECT_EQ(counter, threads * iterations + 1);
}

TEST_F(SystemMutexTest, DeviceTryLock)
{
  cu_managed::system_mutex* mutex = nullptr;
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&mutex),
                              sizeof(cu_managed::system_mutex)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 2 * sizeof(int)),
            cudaSuccess);
  ::new (static_cast<void*>(mutex)) cu_managed::system_mutex();

  try_lock_kernel<<<1, 1>>>(mutex, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 0);

  mutex->~system_mutex();
  cudaFree(mutex);
  cudaFree(out);
}

TEST_F(SystemMutexTest, DeviceLocalMutex)
{
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 3 * sizeof(int)),
            cudaSuccess);

  local_mutex_kernel<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 0);
  EXPECT_EQ(out[2], 1);

  cudaFree(out);
}

TEST_F(SystemMutexTest, HostAndDeviceThreads)
{
  LockedCounter* counter = static_cast<LockedCounter*>(
      cu_managed::host::allocate(sizeof(LockedCounter)));
  ASSERT_NE(counter, nullptr);
  ::new (static_cast<void*>(counter)) LockedCounter();

  constexpr int host_threads = 2;
  constexpr int iterations = 500;
  std::vector<std::thread> helpers;
  for(int t = 0; t < host_threads; ++t)
  {
    helpers.emplace_back([&]() {
      for(int i = 0; i < iterations; ++i)
      {
        cu_managed::system_lock_guard guard(counter->mutex);
        ++counter->value;
      }
    });
  }

  increment<<<2, 32>>>(counter, iterations);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(auto& helper : helpers)
    helper.join();

  EXPECT_EQ(counter->value, (host_threads + 2 * 32) * iterations);

  counter->~LockedCounter();
  cu_managed::host::deallocate(counter);
}
