// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// STL allocator backed by the global managed heap. It is useful for host-side
// containers whose element storage should be visible to CUDA kernels through
// the managed/UVA mapping. The container object itself remains host-side.

#include <cu_managed/allocation_policy.hpp>
#include <cu_managed/host.hpp>

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace cu_managed
{
  /**
   * STL allocator backed by the global managed heap.
   *
   * A default-constructed allocator follows the heap state at construction:
   * managed when the global heap is active, otherwise the ordinary host heap.
   * Construct with true to require managed storage. The allocator is intended
   * for host-side containers whose element storage should be visible to CUDA
   * kernels; the container object itself remains host-side.
   */
  template<class T, allocation_fallback Fallback = allocation_fallback::host_malloc>
  class stl_allocator
  {
  public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    template<class U>
    struct rebind
    {
      using other = stl_allocator<U, Fallback>;
    };

    // The default policy follows the heap state at construction time:
    // managed when a global heap is active, otherwise the ordinary C++ heap.
    // `none` always requires the heap; `host_only` always uses the host heap.
    stl_allocator() noexcept
        : managed_(Fallback == allocation_fallback::host_malloc
                       ? host::heapInitialized()
                       : Fallback == allocation_fallback::none)
    {
    }

    // Explicitly select the managed or ordinary host heap for the
    // host_malloc policy. `none` always requires managed storage and
    // `host_only` always uses ordinary host storage.
    explicit stl_allocator(bool managed) noexcept
        : managed_(Fallback == allocation_fallback::host_malloc
                       ? managed
                       : Fallback == allocation_fallback::none)
    {
    }

    template<class U>
    stl_allocator(const stl_allocator<U, Fallback>& other) noexcept
        : managed_(other.managed_)
    {
    }

    T* allocate(std::size_t count)
    {
      if(count > max_size())
        throw std::bad_alloc();
      if(count == 0)
        count = 1;

      if constexpr(Fallback == allocation_fallback::host_only)
      {
        return std::allocator<T>{}.allocate(count);
      }
      else
      {
        if(!managed_)
          return std::allocator<T>{}.allocate(count);

        if constexpr (!is_supported_allocation_v<T, allocation_fallback::none>)
        {
          throw std::bad_alloc();
        }
        else
        {
          return static_cast<T*>(host::allocate(count * sizeof(T)));
        }
      }
    }

    void deallocate(T* ptr, std::size_t count) noexcept
    {
      if(ptr == nullptr)
        return;
      if constexpr(Fallback == allocation_fallback::host_only)
      {
        std::allocator<T>{}.deallocate(ptr, count);
      }
      else if(managed_)
      {
        try
        {
          host::deallocate(ptr);
        }
        catch(...)
        {
          // Allocator deallocation must not throw. A heap lifetime violation
          // is a caller contract violation; avoid corrupting the system.
        }
      }
      else
      {
        std::allocator<T>{}.deallocate(ptr, count);
      }
    }

    size_type max_size() const noexcept
    {
      return std::numeric_limits<size_type>::max() / sizeof(T);
    }

    bool managed() const noexcept { return managed_; }

    template<class U>
    bool operator==(const stl_allocator<U, Fallback>& other) const noexcept
    {
      return managed_ == other.managed_;
    }

    template<class U>
    bool operator!=(const stl_allocator<U, Fallback>& other) const noexcept
    {
      return !(*this == other);
    }

  private:
    template<class U, allocation_fallback OtherFallback>
    friend class stl_allocator;

    bool managed_ = false;
  };


} // namespace cu_managed
