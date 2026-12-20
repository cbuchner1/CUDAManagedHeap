// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/stl_allocator.hpp>

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

TEST(StlAllocatorCpu, FallsBackWhenNoHeapIsInitialized)
{
  ASSERT_FALSE(cu_managed::host::heapInitialized());

  std::vector<int, cu_managed::stl_allocator<int>> values(8);
  for(int i = 0; i < 8; ++i)
    values[static_cast<std::size_t>(i)] = i * 2;
  EXPECT_EQ(values[7], 14);
}

TEST(StlAllocatorCpu, ExplicitManagedModeFailsWithoutHeap)
{
  ASSERT_FALSE(cu_managed::host::heapInitialized());

  std::vector<int, cu_managed::stl_allocator<int>> values{
      cu_managed::stl_allocator<int>(true)};
  EXPECT_THROW(values.resize(4), std::bad_alloc);
}
