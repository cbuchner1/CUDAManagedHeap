// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Public alignment diagnostics for managed storage.

#include <cu_managed/allocation_policy.hpp>
#include <cu_managed/heap_config.hpp>

#include <cstddef>

namespace cu_managed
{
  /** True when T's alignment is supported by the configured managed heap. */
  template<class T>
  inline constexpr bool is_heap_aligned_v =
      is_supported_allocation_v<T, allocation_fallback::none>;

  /** Function form of is_heap_aligned_v for use in constant expressions. */
  template<class T>
  inline constexpr bool is_heap_aligned() noexcept
  {
    return is_heap_aligned_v<T>;
  }
} // namespace cu_managed
