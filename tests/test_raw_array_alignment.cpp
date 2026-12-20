// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <gtest/gtest.h>

#include <cstdint>

namespace
{
  struct alignas(64) OverAligned
  {
    int value;
  };
}

TEST(RawArrayAlignment, HostFallbackUsesRequestedAlignment)
{
  ASSERT_FALSE(cu_managed::host::heapInitialized());
  auto storage = cu_managed::make_managed_raw_array<
      OverAligned, cu_managed::allocation_fallback::host_malloc>(2);
  ASSERT_TRUE(storage);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(storage.data()) %
                alignof(OverAligned),
            0u);
  cu_managed::construct_at(storage.data(), OverAligned{0});
  EXPECT_EQ(storage.data()->value, 0);
  cu_managed::destroy_at(storage.data());
  storage.reset();

  auto owner = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(
      sizeof(OverAligned), alignof(OverAligned));
  ASSERT_TRUE(owner);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(owner.get()) %
                alignof(OverAligned),
            0u);
  owner.reset();
}
