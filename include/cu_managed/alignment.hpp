#pragma once

// Public alignment diagnostics for managed storage.

#include <cu_managed/heap_config.hpp>

#include <cstddef>

namespace cu_managed
{
  template<class T>
  inline constexpr bool is_heap_aligned_v =
      alignof(T) <= heap_config::dataAlignment;

  template<class T>
  inline constexpr bool is_heap_aligned() noexcept
  {
    return is_heap_aligned_v<T>;
  }
} // namespace cu_managed
