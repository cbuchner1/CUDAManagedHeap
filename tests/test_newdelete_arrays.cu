// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Regression tests for the device array forms of new/delete.
//
// nvcc writes an element-count cookie directly in front of the pointer returned
// by a device array-new. The heap array operators must reserve room for it,
// otherwise every array allocation overwrites the tail of the preceding chunk.
// These tests use 16-byte elements on purpose: the clobber then lands exactly in
// the last element of the neighbouring allocation.

#include <cu_managed/heap.cuh>

#include <cuda/std/complex>
#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

namespace
{
  using Complex = cuda::std::complex<double>;

  constexpr int elementCount = 16;

  __global__ void createNeighbourArrays(int* results, Complex** firstOut, Complex** secondOut)
  {
    Complex* first = new Complex[elementCount];
    for(int i = 0; i < elementCount; ++i)
      first[i] = Complex(1.0 + i, 2.0 + i);

    Complex* second = new Complex[elementCount];
    for(int i = 0; i < elementCount; ++i)
      second[i] = Complex(10.0 + i, 20.0 + i);

    int corrupted = 0;
    for(int i = 0; i < elementCount; ++i)
      if(first[i] != Complex(1.0 + i, 2.0 + i))
        ++corrupted;

    results[0] = corrupted;
    results[1] = static_cast<int>(reinterpret_cast<std::uintptr_t>(first) %
                                  cu_managed::heap_config::dataAlignment);
    results[2] = static_cast<int>(reinterpret_cast<std::uintptr_t>(second) %
                                  cu_managed::heap_config::dataAlignment);

    *firstOut = first;
    *secondOut = second;
  }

  __global__ void destroyArrays(Complex* first, Complex* second)
  {
    delete[] first;
    delete[] second;
  }

  __global__ void reuseAfterDelete(int* results)
  {
    Complex* a = new Complex[elementCount];
    Complex* b = new Complex[elementCount];
    delete[] a;
    delete[] b;

    Complex* c = new Complex[elementCount];
    for(int i = 0; i < elementCount; ++i)
      c[i] = Complex(30.0 + i, 40.0 + i);

    Complex* d = new Complex[elementCount];
    for(int i = 0; i < elementCount; ++i)
      d[i] = Complex(50.0 + i, 60.0 + i);

    int corrupted = 0;
    for(int i = 0; i < elementCount; ++i)
      if(c[i] != Complex(30.0 + i, 40.0 + i))
        ++corrupted;

    results[0] = corrupted;
    results[1] = static_cast<int>(reinterpret_cast<std::uintptr_t>(c) %
                                  cu_managed::heap_config::dataAlignment);

    delete[] c;
    delete[] d;
  }

  __global__ void deallocateManagedArray(int* values)
  {
    cu_managed::deallocate_array(values);
  }

  __global__ void allocateManagedArray(int** out)
  {
    int* values = cu_managed::allocate_array<int>(8);
    for(int i = 0; i < 8; ++i)
      values[i] = i * 3;
    *out = values;
  }

  __global__ void scalarAndArray(int* results)
  {
    double* scalar = new double(3.5);
    Complex* array = new Complex[8];
    for(int i = 0; i < 8; ++i)
      array[i] = Complex(i, -i);

    int corrupted = (*scalar == 3.5) ? 0 : 1;
    for(int i = 0; i < 8; ++i)
      if(array[i] != Complex(i, -i))
        ++corrupted;

    results[0] = corrupted;
    delete[] array;
    delete scalar;
  }
}

class NewDeleteArrayTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    cu_managed::initHeap(16U * 1024U * 1024U);
  }

  void TearDown() override
  {
    cu_managed::destroyHeap();
  }
};

TEST_F(NewDeleteArrayTest, NeighbourArraysKeepTheirContents)
{
  int* results = nullptr;
  Complex** slots = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results), 3 * sizeof(int)), cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slots), 2 * sizeof(Complex*)), cudaSuccess);
  slots[0] = nullptr;
  slots[1] = nullptr;

  createNeighbourArrays<<<1, 1>>>(results, &slots[0], &slots[1]);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(slots[0], nullptr);
  ASSERT_NE(slots[1], nullptr);

  EXPECT_EQ(results[0], 0) << "the second array allocation corrupted the first";
  EXPECT_EQ(results[1], 0) << "array payload must honour heap_config::dataAlignment";
  EXPECT_EQ(results[2], 0) << "array payload must honour heap_config::dataAlignment";

  destroyArrays<<<1, 1>>>(slots[0], slots[1]);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  EXPECT_EQ(cudaFree(slots), cudaSuccess);
  EXPECT_EQ(cudaFree(results), cudaSuccess);
}

TEST_F(NewDeleteArrayTest, DeleteArrayReleasesTheAllocation)
{
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results), 2 * sizeof(int)), cudaSuccess);
  results[0] = -1;
  results[1] = -1;

  reuseAfterDelete<<<1, 1>>>(results);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(results[0], 0) << "reused arrays interfered with each other";
  EXPECT_EQ(results[1], 0) << "array payload must honour heap_config::dataAlignment";

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}

TEST_F(NewDeleteArrayTest, ManagedArrayCrossDeletion)
{
  // Host allocation, device deallocation.
  int* host_array = cu_managed::allocate_array<int>(8);
  for(int i = 0; i < 8; ++i)
    host_array[i] = i + 1;
  deallocateManagedArray<<<1, 1>>>(host_array);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  // Device allocation, host deallocation.
  int** slot = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&slot), sizeof(*slot)), cudaSuccess);
  *slot = nullptr;
  allocateManagedArray<<<1, 1>>>(slot);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  ASSERT_NE(*slot, nullptr);
  for(int i = 0; i < 8; ++i)
    EXPECT_EQ((*slot)[i], i * 3);
  cu_managed::deallocate_array(*slot);
  EXPECT_EQ(cudaFree(slot), cudaSuccess);
}

TEST_F(NewDeleteArrayTest, AllocationSizeCap)
{
  const std::size_t tooLarge = std::numeric_limits<std::size_t>::max() / 2;
  EXPECT_EQ(cu_managed::detail::hostHeap->alloc(tooLarge), nullptr);
  EXPECT_THROW(cu_managed::allocate(tooLarge), std::bad_alloc);
}

TEST_F(NewDeleteArrayTest, ScalarAndArrayAllocationsCoexist)
{
  int* results = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&results), sizeof(int)), cudaSuccess);
  results[0] = -1;

  scalarAndArray<<<1, 1>>>(results);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(results[0], 0);

  EXPECT_EQ(cudaFree(results), cudaSuccess);
}
