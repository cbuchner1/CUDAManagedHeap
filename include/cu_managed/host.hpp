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
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

namespace cu_managed
{
  namespace host
  {
    // True when a CUDA device with managed memory is available. This does not
    // initialize the heap.
    bool available() noexcept;

    bool heapInitialized() noexcept;

    void initHeap(std::size_t memsize = 8U * 1024U * 1024U,
                  std::size_t maxmemsize = 0);
    bool initHeapIfAvailable(std::size_t memsize = 8U * 1024U * 1024U,
                             std::size_t maxmemsize = 0);
    void reinitHeap();
    void destroyHeap();

    // Throwing allocation from the global managed heap.
    void* allocate(std::size_t bytes);
    void deallocate(void* ptr);

    // Portable non-throwing layer: nullptr on failure, no exceptions.
    void* try_allocate(std::size_t bytes) noexcept;
    void try_deallocate(void* ptr) noexcept;

    // Compatibility-style allocation with an ordinary malloc/free fallback when
    // no managed heap is active. This is intended for host code that must also
    // work without a GPU.
    void* allocate_or_malloc(std::size_t bytes);
    void deallocate_or_free(void* ptr) noexcept;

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
  } // namespace host
} // namespace cu_managed
