// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <thread>

namespace
{
  struct Payload
  {
    __host__ __device__ explicit Payload(int initial = 0) : value(initial) {}
    __host__ __device__ ~Payload() {}
    int value;
  };

  struct DeviceRefTracked : cu_managed::device_ref_counted<DeviceRefTracked>
  {
    __device__ DeviceRefTracked(int initial, int* counter)
        : value(initial), destroyed(counter)
    {
    }

    __device__ ~DeviceRefTracked()
    {
      if(destroyed)
        atomicAdd(destroyed, 1);
    }

    int value;
    int* destroyed;
  };

  struct DeviceTrackedPayload
  {
    __device__ DeviceTrackedPayload(int initial, int* counter)
        : value(initial), destroyed(counter)
    {
    }

    __device__ ~DeviceTrackedPayload()
    {
      if(destroyed)
        atomicAdd(destroyed, 1);
    }

    int value;
    int* destroyed;
  };

  struct RefPayload : cu_managed::managed_ref_counted<RefPayload>
  {
    __host__ __device__ explicit RefPayload(int initial = 0)
        : value(initial)
    {
    }
    __host__ __device__ ~RefPayload() {}
    int value;
  };

  using SharedPayload = cu_managed::managed_shared_ptr<Payload>;
  using WeakPayload = cu_managed::managed_weak_ptr<Payload>;

  __global__ void useShared(SharedPayload* slot, int* out)
  {
    SharedPayload local = *slot;
    out[0] = local->value;
  }

  __global__ void releaseShared(SharedPayload* slot)
  {
    slot->reset();
  }

  __global__ void allocateAndDropShared()
  {
    auto local = cu_managed::make_managed_shared<Payload>(5);
    (void)local;
  }

  __global__ void createShared(SharedPayload* slot)
  {
    *slot = cu_managed::make_managed_shared<Payload>(67);
  }

  __global__ void useWeak(WeakPayload* slot, int* out)
  {
    if(auto local = slot->lock())
      out[0] = local->value;
  }

  __global__ void useDeviceShared(int* destroyed, int* out)
  {
    auto first = cu_managed::make_device_shared<DeviceTrackedPayload>(
        101, destroyed);
    auto second = first;
    out[0] = second->value;
    out[1] = static_cast<int>(first.use_count());
  }

  __global__ void useDeviceWeak(int* destroyed, int* out)
  {
    auto first = cu_managed::make_device_shared<DeviceTrackedPayload>(
        103, destroyed);
    cu_managed::device_weak_ptr<DeviceTrackedPayload> weak = first.weak();
    out[0] = static_cast<int>(weak.use_count());
    first.reset();
    out[1] = weak.expired() ? 1 : 0;
    out[2] = static_cast<int>(weak.use_count());
    auto locked = weak.lock();
    out[3] = locked ? 1 : 0;
  }

  __global__ void useDeviceIntrusive(int* destroyed, int* out)
  {
    auto first = cu_managed::make_device_intrusive<DeviceRefTracked>(
        107, destroyed);
    auto second = first;
    out[0] = second->value;
    out[1] = static_cast<int>(first.use_count());
  }

  __global__ void useDeviceUnique(int* out)
  {
    cu_managed::device_unique_ptr<Payload> local =
        cu_managed::make_device_unique<Payload>(71);
    out[0] = local->value;
  }

  __global__ void useIntrusive(int* out)
  {
    auto local = cu_managed::make_managed_intrusive<RefPayload>(83);
    out[0] = local->value;
  }

  __global__ void setPayload(Payload* payload)
  {
    payload->value = 97;
  }

  __global__ void retainSharedLoop(SharedPayload* slot, int iterations)
  {
    int sum = 0;
    for(int i = 0; i < iterations; ++i)
    {
      SharedPayload local = *slot;
      sum += local->value;
    }
    if(sum == -1)
      *slot = SharedPayload();
  }

  class ManagedPtrTest : public ::testing::Test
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

TEST_F(ManagedPtrTest, SharedAndWeakHostBasics)
{
  auto shared = cu_managed::make_managed_shared<Payload>(41);
  EXPECT_EQ(shared.use_count(), 1u);
  EXPECT_EQ(shared->value, 41);

  cu_managed::managed_shared_ptr<Payload> copy = shared;
  EXPECT_EQ(shared.use_count(), 2u);

  cu_managed::managed_weak_ptr<Payload> weak(shared);
  {
    auto locked = weak.lock();
    ASSERT_TRUE(locked);
    EXPECT_EQ(locked->value, 41);
  }
  EXPECT_FALSE(weak.expired());

  copy.reset();
  shared.reset();
  EXPECT_TRUE(weak.expired());
  EXPECT_FALSE(weak.lock());
}

TEST_F(ManagedPtrTest, DeviceCopiesAndReleases)
{
  auto shared = cu_managed::make_managed_shared<Payload>(53);
  SharedPayload* slot = static_cast<SharedPayload*>(
      cu_managed::host::allocate(sizeof(SharedPayload)));
  ASSERT_NE(slot, nullptr);
  ::new (static_cast<void*>(slot)) SharedPayload(shared);
  EXPECT_EQ(shared.use_count(), 2u);

  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(int)),
            cudaSuccess);
  useShared<<<1, 1>>>(slot, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(*out, 53);
  EXPECT_EQ(shared.use_count(), 2u);

  releaseShared<<<1, 1>>>(slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_FALSE(*slot);
  EXPECT_EQ(shared.use_count(), 1u);

  cudaFree(out);
  slot->~SharedPayload();
  cu_managed::host::deallocate(slot);
}

TEST_F(ManagedPtrTest, DeviceAllocationAndLastRelease)
{
  allocateAndDropShared<<<1, 1>>>();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(ManagedPtrTest, IntrusiveHostBasics)
{
  cu_managed::managed_intrusive_ptr<RefPayload> ptr =
      cu_managed::make_managed_intrusive<RefPayload>(61);
  EXPECT_EQ(ptr.use_count(), 1u);
  {
    auto copy = ptr;
    EXPECT_EQ(ptr.use_count(), 2u);
    EXPECT_EQ(copy->value, 61);
  }
  EXPECT_EQ(ptr.use_count(), 1u);
  ptr.reset();
  EXPECT_FALSE(ptr);
}

TEST_F(ManagedPtrTest, HostUniquePointer)
{
  cu_managed::host_unique_ptr<Payload> payload =
      cu_managed::make_host_unique<Payload>(89);
  ASSERT_TRUE(payload);
  setPayload<<<1, 1>>>(payload.get());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(payload->value, 97);
}

TEST_F(ManagedPtrTest, DeviceUniquePointer)
{
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(int)),
            cudaSuccess);
  useDeviceUnique<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(*out, 71);
  cudaFree(out);
}

TEST_F(ManagedPtrTest, DeviceCreatesSharedPointer)
{
  SharedPayload* slot = static_cast<SharedPayload*>(
      cu_managed::host::allocate(sizeof(SharedPayload)));
  ASSERT_NE(slot, nullptr);
  ::new (static_cast<void*>(slot)) SharedPayload();
  createShared<<<1, 1>>>(slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_TRUE(*slot);
  EXPECT_EQ((*slot)->value, 67);
  EXPECT_EQ(slot->use_count(), 1u);
  slot->reset();
  slot->~SharedPayload();
  cu_managed::host::deallocate(slot);
}

TEST_F(ManagedPtrTest, WeakPointerOnDevice)
{
  auto shared = cu_managed::make_managed_shared<Payload>(73);
  WeakPayload* slot = static_cast<WeakPayload*>(
      cu_managed::host::allocate(sizeof(WeakPayload)));
  ASSERT_NE(slot, nullptr);
  ::new (static_cast<void*>(slot)) WeakPayload(shared);

  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(int)),
            cudaSuccess);
  useWeak<<<1, 1>>>(slot, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(*out, 73);

  cudaFree(out);
  slot->~WeakPayload();
  cu_managed::host::deallocate(slot);
}

TEST_F(ManagedPtrTest, IntrusivePointerOnDevice)
{
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(int)),
            cudaSuccess);
  useIntrusive<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(*out, 83);
  cudaFree(out);
}

TEST_F(ManagedPtrTest, ConcurrentHostDeviceRetainRelease)
{
  int concurrent = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&concurrent,
                                   cudaDevAttrConcurrentManagedAccess, 0),
            cudaSuccess);
  if(!concurrent)
    GTEST_SKIP() << "concurrent managed access is not supported";

  auto shared = cu_managed::make_managed_shared<Payload>(53);
  SharedPayload* slot = static_cast<SharedPayload*>(
      cu_managed::host::allocate(sizeof(SharedPayload)));
  ASSERT_NE(slot, nullptr);
  ::new (static_cast<void*>(slot)) SharedPayload(shared);

  constexpr int iterations = 5000;
  std::thread host([slot]() {
    int sum = 0;
    for(int i = 0; i < iterations; ++i)
    {
      SharedPayload local = *slot;
      sum += local->value;
    }
    if(sum == -1)
      (void)0;
  });
  retainSharedLoop<<<1, 1>>>(slot, iterations);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  host.join();
  EXPECT_EQ(shared.use_count(), 2u);

  slot->~SharedPayload();
  cu_managed::host::deallocate(slot);
}

TEST_F(ManagedPtrTest, DeviceSharedPointer)
{
  int* destroyed = nullptr;
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&destroyed), sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 2 * sizeof(int)),
            cudaSuccess);
  *destroyed = 0;

  useDeviceShared<<<1, 1>>>(destroyed, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 101);
  EXPECT_EQ(out[1], 2);
  EXPECT_EQ(*destroyed, 1);

  cudaFree(destroyed);
  cudaFree(out);
}

TEST_F(ManagedPtrTest, DeviceWeakPointer)
{
  int* destroyed = nullptr;
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&destroyed), sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 4 * sizeof(int)),
            cudaSuccess);
  *destroyed = 0;

  useDeviceWeak<<<1, 1>>>(destroyed, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 1);
  EXPECT_EQ(out[2], 0);
  EXPECT_EQ(out[3], 0);
  EXPECT_EQ(*destroyed, 1);

  cudaFree(destroyed);
  cudaFree(out);
}

TEST_F(ManagedPtrTest, DeviceIntrusivePointer)
{
  int* destroyed = nullptr;
  int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&destroyed), sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 2 * sizeof(int)),
            cudaSuccess);
  *destroyed = 0;

  useDeviceIntrusive<<<1, 1>>>(destroyed, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 107);
  EXPECT_EQ(out[1], 2);
  EXPECT_EQ(*destroyed, 1);

  cudaFree(destroyed);
  cudaFree(out);
}
