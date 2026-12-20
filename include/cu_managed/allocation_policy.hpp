// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Allocation fallback policy and alignment support queries.
//
// The policy is a compile-time property of an allocation API. It never changes
// the alignment of a returned pointer: an unsupported combination fails at
// compile time (where the type is known) or at run time instead of returning
// storage that is less aligned than requested.

#include <cu_managed/heap_config.hpp>

#include <cstddef>
#include <type_traits>

namespace cu_managed
{
  /** Policy for the host side of a raw allocation. */
  enum class allocation_fallback
  {
    /** Require the managed heap; the host throws if no heap is active. */
    none,
    /**
     * Use the managed heap when active, otherwise host allocation. A type
     * whose alignment exceeds the configured heap alignment is only accepted
     * by the fallback while the heap is inactive; an active heap rejects it
     * rather than returning under-aligned storage.
     */
    host_malloc,
    /**
     * Always use host allocation, even when a managed heap is active. This is
     * for host-only storage and the CPU-only package; device code traps.
     */
    host_only
  };

  /**
   * True when T can be allocated with the selected policy.
   *
   * `host_only` can satisfy arbitrary valid C++ alignments through
   * std::aligned_alloc. The managed heap and the managed-or-host policy are
   * bounded by heap_config::dataAlignment because the heap may be the active
   * allocator.
   */
  template<class T, allocation_fallback Fallback>
  inline constexpr bool is_supported_allocation_v =
      Fallback == allocation_fallback::host_only
          ? std::is_object_v<T>
          : alignof(T) <= heap_config::dataAlignment;

  /** Function form of is_supported_allocation_v for constant expressions. */
  template<class T, allocation_fallback Fallback>
  inline constexpr bool is_supported_allocation() noexcept
  {
    return is_supported_allocation_v<T, Fallback>;
  }
} // namespace cu_managed
