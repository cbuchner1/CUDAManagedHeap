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
  auto object = cu_managed::make_managed<TestObject>(23);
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
