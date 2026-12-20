// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/cuda_error.cuh>
#include <cu_managed/host.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

struct Counted
{
  Counted() { ++constructed; }
  ~Counted() { ++destroyed; }
  int value = 0;
  static int constructed;
  static int destroyed;
};

int Counted::constructed = 0;
int Counted::destroyed = 0;

struct Throwing
{
  Throwing()
  {
    if(++constructed == 2)
      throw std::runtime_error("constructor failure");
  }
  ~Throwing() {}
  static int constructed;
};

int Throwing::constructed = 0;

class HostApiTest : public ::testing::Test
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

TEST_F(HostApiTest, PlainCppAllocation)
{
  int* block = static_cast<int*>(cu_managed::host::allocate(4 * sizeof(int)));
  for(int i = 0; i < 4; ++i)
    block[i] = 10 + i;
  EXPECT_EQ(block[3], 13);
  cu_managed::host::deallocate(block);

  int* array = cu_managed::host::allocate_array<int>(6);
  for(int i = 0; i < 6; ++i)
    array[i] = 20 + i;
  EXPECT_EQ(array[5], 25);
  cu_managed::host::deallocate_array(array);

  auto object = cu_managed::host::make<int>(31);
  EXPECT_EQ(*object, 31);
}

TEST_F(HostApiTest, TryLayerReturnsNullInsteadOfThrowing)
{
  void* block = cu_managed::host::try_allocate(32);
  ASSERT_NE(block, nullptr);
  cu_managed::host::try_deallocate(block);
  EXPECT_EQ(cu_managed::host::try_allocate(
                std::numeric_limits<std::size_t>::max() / 2),
            nullptr);
}

TEST_F(HostApiTest, ArrayConstructionAndExceptionSafety)
{
  Counted::constructed = 0;
  Counted::destroyed = 0;
  Counted* counted = cu_managed::host::allocate_array<Counted>(3);
  EXPECT_EQ(Counted::constructed, 3);
  cu_managed::host::deallocate_array(counted);
  EXPECT_EQ(Counted::destroyed, 3);

  Throwing::constructed = 0;
  EXPECT_THROW(cu_managed::host::allocate_array<Throwing>(3),
               std::runtime_error);
  EXPECT_EQ(Throwing::constructed, 2);
}

TEST(CudaErrorHelper, CheckedCallsAndErrors)
{
  EXPECT_NO_THROW(CUDA_CHECKED_CALL(cudaSuccess));
  (void)cudaGetLastError();
  EXPECT_NO_THROW(CUDA_CHECK_ERROR());

  EXPECT_THROW(CUDA::checkError(cudaErrorInvalidValue, "cuda_error_test", 7),
               CUDA::error);
  try
  {
    CUDA::checkError(cudaErrorInvalidValue, "cuda_error_test", 7);
    FAIL() << "CUDA::checkError must throw for a failed CUDA result";
  }
  catch(const CUDA::error& error)
  {
    const std::string message = error.what();
    EXPECT_NE(message.find("cuda_error_test(7): error: "), std::string::npos);
    EXPECT_NE(message.find(cudaGetErrorString(cudaErrorInvalidValue)),
              std::string::npos);
  }

  EXPECT_STREQ(CUDA::error(cudaErrorInvalidValue).what(),
               cudaGetErrorString(cudaErrorInvalidValue));
}

TEST_F(HostApiTest, HostOnlyCompilationAndFallback)
{
  EXPECT_TRUE(cu_managed::host::heapInitialized());
  const std::size_t tooLarge = std::numeric_limits<std::size_t>::max() / 2;
  EXPECT_THROW(cu_managed::host::allocate(tooLarge), std::bad_alloc);
  EXPECT_EQ(cu_managed::host::allocate_or_malloc(tooLarge), nullptr);
}
