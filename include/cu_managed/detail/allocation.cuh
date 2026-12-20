// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Explicit raw-allocation policy for host/device code. Host fallback is
// selected by the template argument; it never silently changes on device.

#include <cu_managed/allocation_policy.hpp>
#include <cu_managed/host.hpp>

#if defined(__CUDACC__)
#include <cu_managed/global_heap.cuh>
#endif

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <new>

#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#endif

namespace cu_managed
{
  /**
   * Allocate raw storage.
   *
   * Host with host_malloc uses the active managed heap, otherwise malloc. Host
   * with none requires the managed heap and throws std::bad_alloc if it is
   * unavailable. Device allocation always uses the managed heap and traps on
   * failure.
   */
  template<allocation_fallback Fallback = allocation_fallback::host_malloc>
  __host__ __device__ void* allocate_bytes(std::size_t bytes)
  {
    if(bytes == 0)
      bytes = 1;
#if defined(__CUDA_ARCH__)
    if constexpr(Fallback == allocation_fallback::host_only)
      __trap();
    else
      return cu_managed::allocate(bytes);
#else
    if constexpr(Fallback == allocation_fallback::host_only)
    {
      void* pointer = std::malloc(bytes);
      if(pointer == nullptr)
        throw std::bad_alloc();
      return pointer;
    }
    else if constexpr(Fallback == allocation_fallback::host_malloc)
    {
      void* pointer = cu_managed::host::allocate_or_malloc(bytes);
      if(pointer == nullptr)
        throw std::bad_alloc();
      return pointer;
    }
    else
    {
      return cu_managed::host::allocate(bytes);
    }
#endif
  }

  /**
   * Release storage obtained with the same policy passed to allocate_bytes.
   *
   * Host host_malloc returns managed blocks to the heap or malloc blocks to
   * free, inferring the source from current heap state. The heap lifetime and
   * device binding must not change between allocation and release; use
   * allocate_raw()/deallocate_raw() when that lifetime can vary. Host none and
   * device calls return managed blocks to the managed heap.
   */
  template<allocation_fallback Fallback = allocation_fallback::host_malloc>
  __host__ __device__ void deallocate_bytes(void* pointer) noexcept
  {
    if(pointer == nullptr)
      return;
#if defined(__CUDA_ARCH__)
    if constexpr(Fallback == allocation_fallback::host_only)
      __trap();
    else
      cu_managed::deallocate(pointer);
#else
    if constexpr(Fallback == allocation_fallback::host_only)
      std::free(pointer);
    else if constexpr(Fallback == allocation_fallback::host_malloc)
      cu_managed::host::deallocate_or_free(pointer);
    else
      cu_managed::host::deallocate(pointer);
#endif
  }

  /** Origin of a raw pointer, used to select the matching deallocation. */
  enum class allocation_source
  {
    managed_heap,
    host_malloc
  };

  /**
   * A pointer together with the source that must release it.
   *
   * Unlike the pointer-only helpers, deallocation does not infer the source
   * from current heap state. The handle is trivially copyable and is returned
   * by allocate_raw() and managed_raw_allocation::release().
   */
  struct raw_allocation
  {
    void* pointer = nullptr;
    allocation_source source = allocation_source::managed_heap;

    __host__ __device__ explicit operator bool() const noexcept
    {
      return pointer != nullptr;
    }

    __host__ __device__ void* get() const noexcept
    {
      return pointer;
    }
  };

  /**
   * Allocate raw storage and record its source.
   *
   * The alignment must be a nonzero power of two and must not exceed the
   * configured heap alignment. Host fallback uses aligned host allocation when
   * necessary; invalid alignments throw on the host and trap on the device.
   */
  template<allocation_fallback Fallback = allocation_fallback::host_malloc>
  __host__ __device__ raw_allocation allocate_raw(
      std::size_t bytes, std::size_t alignment = 1)
  {
    if(bytes == 0)
      bytes = 1;
    const bool valid_alignment =
        alignment != 0 && (alignment & (alignment - 1)) == 0;
#if defined(__CUDA_ARCH__)
    if constexpr(Fallback == allocation_fallback::host_only)
      __trap();
    if(!valid_alignment || alignment > heap_config::dataAlignment)
      __trap();
    return {cu_managed::allocate(bytes), allocation_source::managed_heap};
#else
    if(!valid_alignment)
      throw std::bad_alloc();

    auto host_fallback = [&]() -> raw_allocation {
      void* pointer = nullptr;
      if(alignment <= alignof(std::max_align_t))
      {
        pointer = std::malloc(bytes);
      }
      else
      {
        // aligned_alloc requires a size that is a multiple of alignment.
        const std::size_t remainder = bytes % alignment;
        const std::size_t rounded =
            remainder == 0 ? bytes : bytes + (alignment - remainder);
        if(rounded < bytes)
          return {};
        pointer = std::aligned_alloc(alignment, rounded);
      }
      if(pointer == nullptr)
        return {};
      return {pointer, allocation_source::host_malloc};
    };

    if constexpr(Fallback == allocation_fallback::host_only)
    {
      raw_allocation allocation = host_fallback();
      if(!allocation)
        throw std::bad_alloc();
      return allocation;
    }
    else if constexpr(Fallback == allocation_fallback::host_malloc)
    {
      if(!cu_managed::host::heapInitialized())
      {
        raw_allocation allocation = host_fallback();
        if(!allocation)
          throw std::bad_alloc();
        return allocation;
      }
      if(alignment > heap_config::dataAlignment)
        throw std::bad_alloc();
      return {cu_managed::host::allocate(bytes),
              allocation_source::managed_heap};
    }
    else
    {
      if(alignment > heap_config::dataAlignment)
        throw std::bad_alloc();
      return {cu_managed::host::allocate(bytes),
              allocation_source::managed_heap};
    }
#endif
  }
  /** Release a raw allocation using its recorded source. */
  __host__ __device__ inline void deallocate_raw(raw_allocation allocation) noexcept
  {
    if(allocation.pointer == nullptr)
      return;
#if defined(__CUDA_ARCH__)
    if(allocation.source == allocation_source::host_malloc)
    {
      __trap();
    }
    cu_managed::deallocate(allocation.pointer);
#else
    if(allocation.source == allocation_source::host_malloc)
      std::free(allocation.pointer);
    else
      cu_managed::host::deallocate(allocation.pointer);
#endif
  }

  /**
   * RAII owner for a raw allocation.
   *
   * It keeps the provenance record and releases through deallocate_raw() when
   * it goes out of scope. The owner is move-only. A host_malloc-backed owner
   * must be destroyed on the host; deallocate_raw() traps on the device if a
   * host allocation reaches it.
   */
  class managed_raw_allocation
  {
  public:
    __host__ __device__ managed_raw_allocation() noexcept {}

    __host__ __device__ explicit managed_raw_allocation(
        raw_allocation allocation) noexcept
        : allocation_(allocation)
    {
    }

    managed_raw_allocation(const managed_raw_allocation&) = delete;
    managed_raw_allocation& operator=(const managed_raw_allocation&) = delete;

    __host__ __device__ managed_raw_allocation(
        managed_raw_allocation&& other) noexcept
        : allocation_(other.allocation_)
    {
      other.allocation_ = {};
    }

    __host__ __device__ managed_raw_allocation& operator=(
        managed_raw_allocation&& other) noexcept
    {
      if(this != &other)
      {
        reset();
        allocation_ = other.allocation_;
        other.allocation_ = {};
      }
      return *this;
    }

    __host__ __device__ ~managed_raw_allocation()
    {
      reset();
    }

    __host__ __device__ void* get() const noexcept
    {
      return allocation_.pointer;
    }

    __host__ __device__ allocation_source source() const noexcept
    {
      return allocation_.source;
    }

    __host__ __device__ explicit operator bool() const noexcept
    {
      return allocation_.pointer != nullptr;
    }

    __host__ __device__ raw_allocation release() noexcept
    {
      raw_allocation result = allocation_;
      allocation_ = {};
      return result;
    }

    /** Adopt a different allocation, releasing the old one first. If the
     * pointer is unchanged, only the recorded source is updated; pointer and
     * source must describe the same allocation. */
    __host__ __device__ void reset(raw_allocation allocation) noexcept
    {
      if(allocation_.pointer == allocation.pointer)
      {
        allocation_ = allocation;
        return;
      }
      reset();
      allocation_ = allocation;
    }

    __host__ __device__ void reset() noexcept
    {
      if(allocation_.pointer != nullptr)
      {
        deallocate_raw(allocation_);
        allocation_ = {};
      }
    }

    __host__ __device__ void swap(managed_raw_allocation& other) noexcept
    {
      raw_allocation allocation = allocation_;
      allocation_ = other.allocation_;
      other.allocation_ = allocation;
    }

  private:
    raw_allocation allocation_;
  };

  /** Allocate raw storage and return it in an RAII owner. */
  template<allocation_fallback Fallback = allocation_fallback::host_malloc>
  __host__ __device__ managed_raw_allocation make_managed_raw_allocation(
      std::size_t bytes, std::size_t alignment = 1)
  {
    return managed_raw_allocation(allocate_raw<Fallback>(bytes, alignment));
  }
} // namespace cu_managed
