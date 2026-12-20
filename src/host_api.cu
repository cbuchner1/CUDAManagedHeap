// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/global_heap.cuh>
#include <cu_managed/host.hpp>

#include <cstdlib>

namespace cu_managed
{
  namespace detail
  {
    void deallocate_host_or_managed(void* pointer) noexcept
    {
      if(pointer == nullptr)
        return;
      if(hostHeap != nullptr &&
         hostHeap->contains(pointer))
      {
        // A pointer inside the active arena is managed storage. Do not free
        // it through the host allocator if the current device is wrong.
        if(onHeapDevice())
          hostHeap->dealloc(pointer);
        return;
      }
      // No active heap, or a host-fallback allocation made while the heap was
      // inactive. Host-malloc storage is always outside the managed arena.
      std::free(pointer);
    }
  } // namespace detail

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

  } // namespace host
} // namespace cu_managed
