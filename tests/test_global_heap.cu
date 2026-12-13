#include <cu_managed/global_heap.cuh>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <atomic>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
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
      if(cu_managed::hostHeap != nullptr)
        cu_managed::destroyHeap();
    }
  };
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
