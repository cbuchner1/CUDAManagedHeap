// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Host-only consumer API. This header is valid in plain C++ translation units
// (g++/clang++ without CUDA); the implementation is compiled into the target
// by cu_managed_enable_host_api() and talks to the CUDA runtime.
//
// "Host-only" describes the source API, not the link: the final target still
// requires CUDA::cudart and a device-link step.

#include <cu_managed/detail/array_header.hpp>
#include <cu_managed/heap_config.hpp>
#include <cu_managed/alignment.hpp>

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

namespace cu_managed
{
  /** Host-only consumer API for the global managed heap. */
  namespace host
  {
    /** True when a CUDA device with managed memory is available. This does not
     * initialize the heap. */
    bool available() noexcept;

    /** True when the global managed heap is currently active. */
    bool heapInitialized() noexcept;

    /** Initialize the global managed heap on the current device. Throws on
     * failure. */
    void initHeap(std::size_t memsize = 8U * 1024U * 1024U,
                  std::size_t maxmemsize = 0);

    /** Initialize the global heap if a usable device is available; returns
     * false instead of throwing when no suitable device exists. */
    bool initHeapIfAvailable(std::size_t memsize = 8U * 1024U * 1024U,
                             std::size_t maxmemsize = 0);

    /** Destroy and reinitialize the global heap with its previous sizes. */
    void reinitHeap();

    /** Synchronize CUDA work and destroy the global heap. */
    void destroyHeap();

    /** Throwing allocation from the global managed heap. */
    void* allocate(std::size_t bytes);

    /** Return a managed allocation to the global heap. */
    void deallocate(void* ptr);

    /** Portable non-throwing allocation layer: returns nullptr on failure,
     * never throws. */
    void* try_allocate(std::size_t bytes) noexcept;

    /** Non-throwing deallocation matching try_allocate(). */
    void try_deallocate(void* ptr) noexcept;

    /** Allocate from the managed heap when active, otherwise from malloc. */
    void* allocate_or_malloc(std::size_t bytes);

    /** Free an allocation made by allocate_or_malloc(). */
    void deallocate_or_free(void* ptr) noexcept;

    /** Allocate and construct a runtime-sized array in managed storage. */
    template<class T>
    T* allocate_array(std::size_t count)
    {
      static_assert(cu_managed::is_heap_aligned_v<T>,
                    "T requires more alignment than the managed heap provides");
      if(count > static_cast<std::size_t>(UINT32_MAX) ||
         (!heap_config::large_allocations &&
          count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T)) ||
         count > (std::numeric_limits<std::size_t>::max() - array_header_bytes<T>()) / sizeof(T))
        throw std::bad_alloc();

      constexpr std::size_t header = array_header_bytes<T>();
      void* base = allocate(header + count * sizeof(T));
      *static_cast<std::uint32_t*>(base) = static_cast<std::uint32_t>(count);
      T* data = reinterpret_cast<T*>(static_cast<char*>(base) + header);

      std::size_t constructed = 0;
      try
      {
        for(; constructed < count; ++constructed)
          ::new (static_cast<void*>(data + constructed)) T;
      }
      catch(...)
      {
        for(std::size_t i = 0; i < constructed; ++i)
          data[i].~T();
        deallocate(base);
        throw;
      }
      return data;
    }

    /** Destroy and deallocate an array made by allocate_array(). */
    template<class T>
    void deallocate_array(T* ptr)
    {
      if(ptr == nullptr)
        return;
      constexpr std::size_t header = array_header_bytes<T>();
      void* base = static_cast<void*>(reinterpret_cast<char*>(ptr) - header);
      const std::uint32_t count = *static_cast<std::uint32_t*>(base);
      for(std::size_t i = 0; i < count; ++i)
        ptr[i].~T();
      deallocate(base);
    }

    /** Unique-pointer deleter for objects allocated with host::allocate(). */
    template<class T>
    struct deleter
    {
      void operator()(T* ptr) const noexcept
      {
        if(ptr == nullptr)
          return;
        ptr->~T();
        deallocate(ptr);
      }
    };

    /** Allocate and construct one object in the global managed heap. */
    template<class T, class... Args>
    std::unique_ptr<T, deleter<T>> make(Args&&... args)
    {
      static_assert(cu_managed::is_heap_aligned_v<T>,
                    "T requires more alignment than the managed heap provides");
      if(sizeof(T) > static_cast<std::size_t>(UINT32_MAX))
        throw std::bad_alloc();

      void* memory = allocate(sizeof(T));
      try
      {
        T* object = ::new(memory) T(std::forward<Args>(args)...);
        return std::unique_ptr<T, deleter<T>>(object);
      }
      catch(...)
      {
        deallocate(memory);
        throw;
      }
    }

#if defined(CU_MANAGED_HOST_ONLY)

  // Host-only package implementation. There is no managed heap, CUDA runtime,
  // or device code in this build. Host-fallback allocation is available;
  // strict managed allocation fails as it would in a CUDA build without an
  // initialized heap.
  inline bool available() noexcept { return false; }
  inline bool heapInitialized() noexcept { return false; }

  inline void initHeap(std::size_t, std::size_t)
  {
    throw std::logic_error(
        "cu_managed: the host-only package has no managed heap");
  }

  inline bool initHeapIfAvailable(std::size_t, std::size_t)
  {
    return false;
  }

  inline void reinitHeap()
  {
    throw std::logic_error(
        "cu_managed: the host-only package has no managed heap");
  }

  inline void destroyHeap() {}

  inline void* allocate(std::size_t)
  {
    throw std::bad_alloc();
  }

  inline void deallocate(void*) {}

  inline void* try_allocate(std::size_t) noexcept { return nullptr; }
  inline void try_deallocate(void*) noexcept {}

  inline void* allocate_or_malloc(std::size_t bytes)
  {
    return std::malloc(bytes == 0 ? 1 : bytes);
  }

  inline void deallocate_or_free(void* ptr) noexcept
  {
    std::free(ptr);
  }

#endif // CU_MANAGED_HOST_ONLY
  } // namespace host
} // namespace cu_managed
