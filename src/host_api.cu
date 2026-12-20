// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/global_heap.cuh>
#include <cu_managed/host.hpp>

#include <cstdlib>

namespace cu_managed
{
  namespace host
  {
    bool available() noexcept
    {
      try
      {
        detail::requireManagedMemory();
        return true;
      }
      catch(...)
      {
        return false;
      }
    }

    bool heapInitialized() noexcept
    {
      return detail::hostHeap != nullptr;
    }

    void initHeap(std::size_t memsize, std::size_t maxmemsize)
    {
      cu_managed::initHeap(memsize, maxmemsize);
    }

    bool initHeapIfAvailable(std::size_t memsize, std::size_t maxmemsize)
    {
      return cu_managed::initHeapIfAvailable(memsize, maxmemsize);
    }

    void reinitHeap()
    {
      cu_managed::reinitHeap();
    }

    void destroyHeap()
    {
      cu_managed::destroyHeap();
    }

    void* allocate(std::size_t bytes)
    {
      return cu_managed::allocate(bytes);
    }

    void deallocate(void* ptr)
    {
      cu_managed::deallocate(ptr);
    }

    void* try_allocate(std::size_t bytes) noexcept
    {
      return cu_managed::try_allocate(bytes);
    }

    void try_deallocate(void* ptr) noexcept
    {
      cu_managed::try_deallocate(ptr);
    }

    void* allocate_or_malloc(std::size_t bytes)
    {
      if(detail::hostHeap == nullptr)
        return std::malloc(bytes);
      if(!detail::onHeapDevice())
        return nullptr;
      if(!heap_config::large_allocations &&
         bytes > static_cast<std::size_t>(UINT32_MAX))
        return nullptr;
      return detail::hostHeap->alloc(bytes);
    }

    void deallocate_or_free(void* ptr) noexcept
    {
      if(ptr == nullptr)
        return;
      if(detail::hostHeap != nullptr &&
         detail::hostHeap->contains(ptr))
      {
        // A pointer inside the active arena is managed storage. Do not free
        // it through the host allocator if the current device is wrong.
        if(detail::onHeapDevice())
          detail::hostHeap->dealloc(ptr);
        return;
      }
      // No active heap, or a host-fallback allocation made while the heap was
      // inactive. Host-malloc storage is always outside the managed arena.
      std::free(ptr);
    }
  } // namespace host
} // namespace cu_managed
