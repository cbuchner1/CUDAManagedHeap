// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

namespace
{
  class TestObject : public cu_managed::Object
  {
  public:
    __host__ __device__ explicit TestObject(int initial = 0) : value(initial) {}
    __host__ __device__ ~TestObject() {}

    int value;
  };

  __global__ void createObject(TestObject** out, int value)
  {
    *out = new TestObject(value);
  }

  __global__ void deleteObject(TestObject* object)
  {
    delete object;
  }

  __global__ void setObject(TestObject* object, int value)
  {
    object->value = value;
  }

  __global__ void createObjectArray(TestObject** out, int count, int base)
  {
    TestObject* objects = new TestObject[count];
    for(int i = 0; i < count; ++i)
      objects[i].value = base + i;
    *out = objects;
  }

  __global__ void deleteObjectArray(TestObject* objects)
  {
    delete[] objects;
  }
}

class ManagedObjectTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    cu_managed::initHeap();
  }

  void TearDown() override
  {
    cu_managed::destroyHeap();
  }
};

TEST_F(ManagedObjectTest, HostAllocationAndDeviceAccess)
{
  TestObject* object = new TestObject(5);
  ASSERT_NE(object, nullptr);
  EXPECT_EQ(object->value, 5);

  setObject<<<1, 1>>>(object, 7);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(object->value, 7);

  delete object;
}

TEST_F(ManagedObjectTest, DeviceAllocationAndHostAccess)
{
  TestObject** slot = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slot), sizeof(*slot)), cudaSuccess);
  *slot = nullptr;

  createObject<<<1, 1>>>(slot, 11);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(*slot, nullptr);
  EXPECT_EQ((*slot)->value, 11);

  TestObject* object = *slot;
  setObject<<<1, 1>>>(object, 13);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(object->value, 13);

  delete object;
  cudaFree(slot);
}

TEST_F(ManagedObjectTest, HostAllocationDeviceDelete)
{
  TestObject** slot = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slot), sizeof(*slot)), cudaSuccess);
  *slot = new TestObject(17);
  ASSERT_NE(*slot, nullptr);

  deleteObject<<<1, 1>>>(*slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  cudaFree(slot);
}

TEST_F(ManagedObjectTest, MakeManagedHelper)
{
  auto object = cu_managed::make_host_unique<TestObject>(23);
  ASSERT_NE(object.get(), nullptr);
  EXPECT_EQ(object->value, 23);

  setObject<<<1, 1>>>(object.get(), 29);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(object->value, 29);
}

TEST_F(ManagedObjectTest, ArrayAllocationAndDelete)
{
  TestObject* objects = new TestObject[3];
  ASSERT_NE(objects, nullptr);
  for(int i = 0; i < 3; ++i)
    objects[i].value = 20 + i;

  EXPECT_EQ(objects[0].value, 20);
  EXPECT_EQ(objects[2].value, 22);
  delete[] objects;
}

TEST_F(ManagedObjectTest, DeviceArrayAllocationKeepsNeighbourIntact)
{
  TestObject** slots = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slots), 2 * sizeof(TestObject*)), cudaSuccess);
  slots[0] = nullptr;
  slots[1] = nullptr;

  createObjectArray<<<1, 1>>>(&slots[0], 4, 100);
  createObjectArray<<<1, 1>>>(&slots[1], 4, 200);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(slots[0], nullptr);
  ASSERT_NE(slots[1], nullptr);

  for(int i = 0; i < 4; ++i)
    EXPECT_EQ(slots[0][i].value, 100 + i) << "the second array allocation corrupted the first";

  deleteObjectArray<<<1, 1>>>(slots[0]);
  deleteObjectArray<<<1, 1>>>(slots[1]);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  EXPECT_EQ(cudaFree(slots), cudaSuccess);
}

TEST_F(ManagedObjectTest, HostArrayDeviceDelete)
{
  TestObject* objects = new TestObject[4];
  for(int i = 0; i < 4; ++i)
    objects[i].value = 50 + i;

  deleteObjectArray<<<1, 1>>>(objects);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(ManagedObjectTest, DeviceArrayHostDelete)
{
  TestObject** slots = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slots), sizeof(TestObject*)), cudaSuccess);
  slots[0] = nullptr;

  createObjectArray<<<1, 1>>>(&slots[0], 4, 60);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(slots[0], nullptr);
  for(int i = 0; i < 4; ++i)
    EXPECT_EQ(slots[0][i].value, 60 + i);

  delete[] slots[0];
  EXPECT_EQ(cudaFree(slots), cudaSuccess);
}

TEST_F(ManagedObjectTest, DeviceArrayDeleteReleasesTheAllocation)
{
  TestObject** slots = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slots), sizeof(TestObject*)), cudaSuccess);
  slots[0] = nullptr;

  for(int round = 0; round < 3; ++round)
  {
    createObjectArray<<<1, 1>>>(&slots[0], 4, 40);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NE(slots[0], nullptr);
    EXPECT_EQ(slots[0][0].value, 40);
    EXPECT_EQ(slots[0][3].value, 43);

    deleteObjectArray<<<1, 1>>>(slots[0]);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  EXPECT_EQ(cudaFree(slots), cudaSuccess);
}
