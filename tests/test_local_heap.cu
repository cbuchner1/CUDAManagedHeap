// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/global_heap.cuh>
#include <cu_managed/heap.cuh>
#include <cu_managed/object.cuh>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <memory>

namespace
{
  using LocalHeap = cu_managed::AllocatorFor<cu_managed::heap_config>;

  struct LocalObject
  {
    __host__ __device__ explicit LocalObject(int initial) : value(initial) {}
    int value;
  };

  __global__ void createLocalObject(LocalObject** out)
  {
    *out = new LocalObject(91);
  }

  __global__ void deleteLocalObject(LocalObject* object)
  {
    delete object;
  }

  __global__ void fillOnLocalHeap(LocalHeap* heap, int* output, int count)
  {
    int* values = cu_managed::allocate_array_on<int>(*heap, count);
    for(int i = 0; i < count; ++i)
      values[i] = i * 2;
    for(int i = 0; i < count; ++i)
      output[i] = values[i];
    cu_managed::deallocate_array_on(*heap, values);
  }

  class LocalHeapTest : public ::testing::Test
  {
  protected:
    void SetUp() override
    {
      int count = 0;
      if(cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        GTEST_SKIP() << "no CUDA device";
      heap_ = LocalHeap::create(8U * 1024U * 1024U);
    }

    void TearDown() override
    {
      delete heap_;
      heap_ = nullptr;
    }

    LocalHeap* heap_ = nullptr;
  };
}

TEST_F(LocalHeapTest, ExplicitAllocationHelpers)
{
  int* block = static_cast<int*>(
      cu_managed::allocate_on(*heap_, 4 * sizeof(int)));
  for(int i = 0; i < 4; ++i)
    block[i] = 10 + i;
  EXPECT_EQ(block[3], 13);
  cu_managed::deallocate_on(*heap_, block);

  int* array = cu_managed::allocate_array_on<int>(*heap_, 6);
  for(int i = 0; i < 6; ++i)
    array[i] = 20 + i;
  EXPECT_EQ(array[5], 25);
  cu_managed::deallocate_array_on(*heap_, array);
}

TEST_F(LocalHeapTest, DeviceNewDeleteRedirect)
{
  cu_managed::device_heap_scope redirect(*heap_);

  auto slot = static_cast<LocalObject**>(
      cu_managed::allocate_on(*heap_, sizeof(LocalObject*)));
  *slot = nullptr;

  createLocalObject<<<1, 1>>>(slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(*slot, nullptr);
  EXPECT_EQ((*slot)->value, 91);

  deleteLocalObject<<<1, 1>>>(*slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cu_managed::deallocate_on(*heap_, slot);
}

TEST_F(LocalHeapTest, DeviceArrayOnLocalHeap)
{
  constexpr int count = 6;
  int* output = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&output),
                              count * sizeof(int)), cudaSuccess);

  fillOnLocalHeap<<<1, 1>>>(heap_, output, count);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for(int i = 0; i < count; ++i)
    EXPECT_EQ(output[i], i * 2);
  cudaFree(output);
}

TEST_F(LocalHeapTest, HostUniqueOnLocalHeap)
{
  cu_managed::host_unique_ptr_on<LocalObject, LocalHeap> object =
      cu_managed::make_host_unique_on<LocalObject>(*heap_, 45);
  ASSERT_TRUE(object);
  EXPECT_EQ(object->value, 45);
}
