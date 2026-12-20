// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/allocator.cuh>
#include <cu_managed/heap_config.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

namespace
{
  using alignment_heap =
      cu_managed::AllocatorFor<cu_managed::heap_config>;

  constexpr std::uintptr_t required_alignment = 32;
}

TEST(ManagedHeapAlignment, ChunkAllocations)
{
  std::unique_ptr<alignment_heap> heap(
      alignment_heap::create(8U * 1024U * 1024U, 16U * 1024U * 1024U));
  const std::uint32_t sizes[] = {
      1, 15, 16, 17, 31, 32, 33, 127, 128, 4096, 16383, 16384
  };

  for(std::uint32_t size : sizes)
  {
    void* ptr = heap->alloc(size);
    ASSERT_NE(ptr, nullptr) << "size " << size;
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ptr) % required_alignment, 0u)
        << "size " << size;
    heap->dealloc(ptr);
  }
}

TEST(ManagedHeapAlignment, PageBasedAllocation)
{
  std::unique_ptr<alignment_heap> heap(
      alignment_heap::create(8U * 1024U * 1024U, 16U * 1024U * 1024U));
  void* ptr = heap->alloc(3 * alignment_heap::_pagesize);
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ptr) % required_alignment, 0u);
  heap->dealloc(ptr);
}

TEST(ManagedHeapAlignment, RepeatedChunkAllocations)
{
  std::unique_ptr<alignment_heap> heap(
      alignment_heap::create(8U * 1024U * 1024U, 16U * 1024U * 1024U));
  void* ptrs[4] = {};

  for(void*& ptr : ptrs)
  {
    ptr = heap->alloc(32);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ptr) % required_alignment, 0u);
  }

  for(std::size_t i = 0; i < 4; ++i)
    for(std::size_t j = i + 1; j < 4; ++j)
      EXPECT_NE(ptrs[i], ptrs[j]);

  for(void* ptr : ptrs)
    heap->dealloc(ptr);
}
