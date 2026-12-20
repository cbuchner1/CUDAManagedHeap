// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cuda_runtime.h>

#include "allocator.cuh"
#include <cu_managed/detail/array_header.hpp>
#include "config.hpp"
#include <cu_managed/heap_config.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <type_traits>

// Global host/device access to one managed heap. This header deliberately does
// not replace device new/delete; include heap.cuh for that integration.
//
// The heap configuration is the single cu_managed::heap_config type. CMake's
// cu_managed_configure() generates its header; without that call the installed
// default header aliases heap_config to DefaultHeapConfig.
//
// All translation units that use the device-side heap must share the same heap
// configuration and participate in the same RDC/device link.
namespace cu_managed
{
  /** Allocator type for the active global heap configuration. */
  using heap_t = AllocatorFor<heap_config>;

  static_assert(std::is_same_v<heap_t, AllocatorFor<heap_config>>,
                "global heap type must match the selected configuration");

  // nvcc's device array-new stores the element count in an 8-byte cookie in
  // front of the pointer. The array forms of new/delete reserve one alignment
  // unit so the cookie cannot overwrite the preceding heap chunk.
#if defined(__clang__)
  // Clang follows the Itanium ABI: the array cookie is included in the
  // requested allocation size, so no extra slot is needed.
  inline constexpr std::size_t arrayCookieOverhead = 0;
#else
  inline constexpr std::size_t arrayCookieOverhead = heap_config::dataAlignment;
#endif

  // One host and one device pointer for the whole device-linked program.
  namespace detail
  {
    // Internal heap pointers. Use host::heapInitialized(), the allocation
    // helpers and the lifecycle functions instead of touching these.
    inline heap_t* hostHeap = nullptr;
    inline __device__ heap_t* deviceHeap = nullptr;
  }

  /** Device that owns detail::hostHeap; -1 when no global heap is active. */
  inline int heapDevice = -1;

  /** Initial size of the last initialized pool. */
  inline std::size_t heapSize = 0;

  /** Maximum size of the last initialized pool. */
  inline std::size_t heapMaxSize = 0;

  namespace detail
  {
    inline std::mutex& heapMutex()
    {
      static std::mutex mutex;
      return mutex;
    }

    inline std::uint64_t& initializedConfigSignature()
    {
      static std::uint64_t signature = 0;
      return signature;
    }

    inline void requireManagedMemory()
    {
      int deviceCount = 0;
      if(cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
      {
        cudaGetLastError();
        throw std::runtime_error(
            "cu_managed: no CUDA device is available for the managed heap");
      }

      int device = 0;
      cudaDeviceProp properties{};
      if(cudaGetDevice(&device) != cudaSuccess ||
         cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
         !properties.managedMemory)
      {
        cudaGetLastError();
        throw std::runtime_error(
            "cu_managed: the selected CUDA device has no managed memory/UVA");
      }
    }

    // Upper bound for the managed arena when the caller does not provide one.
    // The pool is a single cudaMallocManaged() range reserved up front, so the
    // safe default is a percentage of currently free device memory rather than
    // nominal total VRAM.
    inline int currentDevice()
    {
      int device = 0;
      CUDA_CHECKED_CALL(cudaGetDevice(&device));
      return device;
    }

    inline bool onHeapDevice() noexcept
    {
      int device = 0;
      if(cudaGetDevice(&device) != cudaSuccess)
      {
        cudaGetLastError();
        return false;
      }
      return device == heapDevice;
    }

    inline std::size_t availableDeviceMemory()
    {
      std::size_t freeBytes = 0;
      std::size_t totalBytes = 0;
      if(cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
        return 0;
      return freeBytes / 100U * heap_config::maxPoolPercent;
    }

    inline heap_t* createHeap(std::size_t memsize, std::size_t maxmemsize)
    {
      heap_t* heap = heap_t::create(memsize, maxmemsize);
      const cudaError_t status = cudaGetLastError();
      if(status != cudaSuccess)
      {
        delete heap;
        throw CUDA::error(status);
      }
      return heap;
    }

    inline void initHeapLocked(std::size_t memsize, std::size_t maxmemsize)
    {
      if(detail::hostHeap != nullptr)
        throw std::logic_error(
            "cu_managed: global heap is already initialized");

      const std::uint64_t signature = heap_config::signature();
      if(initializedConfigSignature() != 0 &&
         initializedConfigSignature() != signature)
      {
        throw std::logic_error(
            "cu_managed: conflicting heap configurations were linked into "
            "this process");
      }

      heapDevice = currentDevice();
      try
      {
        if(maxmemsize == 0)
          maxmemsize = availableDeviceMemory();
        if(maxmemsize < memsize)
          maxmemsize = memsize;

        try
        {
          detail::hostHeap = createHeap(memsize, maxmemsize);
        }
        catch(const CUDA::error&)
        {
          if(maxmemsize == memsize)
            throw;
          maxmemsize = memsize;
          detail::hostHeap = createHeap(memsize, maxmemsize);
        }

        try
        {
          CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
              detail::deviceHeap, &detail::hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
        }
        catch(...)
        {
          delete detail::hostHeap;
          detail::hostHeap = nullptr;
          throw;
        }

        heapSize = memsize;
        heapMaxSize = maxmemsize;
        initializedConfigSignature() = signature;
      }
      catch(...)
      {
        heapDevice = -1;
        throw;
      }
    }

    inline void destroyHeapLocked()
    {
      if(detail::hostHeap == nullptr)
        return;
      if(!onHeapDevice())
        throw std::logic_error(
            "cu_managed: the global heap belongs to a different CUDA device");

      CUDA_CHECKED_CALL(cudaDeviceSynchronize());
      delete detail::hostHeap;
      detail::hostHeap = nullptr;
      heapDevice = -1;
      CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
          detail::deviceHeap, &detail::hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
    }
  } // namespace detail

  /**
   * Initialize the global managed heap on the current device.
   *
   * initHeap/destroyHeap are serialized against each other, but they are not a
   * lock around allocation. No host thread may allocate or deallocate and no
   * kernel may still use the heap while destroyHeap() runs; destroyHeap()
   * synchronizes CUDA work first but cannot protect concurrent host
   * allocations. Throws on failure.
   */
  __host__ inline void initHeap(std::size_t memsize = 8U * 1024U * 1024U,
                                std::size_t maxmemsize = 0)
  {
    detail::requireManagedMemory();
    std::lock_guard<std::mutex> lock(detail::heapMutex());
    detail::initHeapLocked(memsize, maxmemsize);
  }

  /** Synchronize CUDA work, then destroy the global heap. */
  __host__ inline void destroyHeap()
  {
    std::lock_guard<std::mutex> lock(detail::heapMutex());
    detail::destroyHeapLocked();
  }

  /** Destroy and reinitialize the global heap with its previous sizes. */
  __host__ inline void reinitHeap()
  {
    std::lock_guard<std::mutex> lock(detail::heapMutex());
    const std::size_t memsize = heapSize != 0 ? heapSize : 8U * 1024U * 1024U;
    const std::size_t maxmemsize = heapMaxSize;
    detail::destroyHeapLocked();
    detail::initHeapLocked(memsize, maxmemsize);
  }

  /** Initialize the global heap if a usable device is available; returns false
   * instead of throwing when no suitable device exists. */
  __host__ inline bool initHeapIfAvailable(
      std::size_t memsize = 8U * 1024U * 1024U,
      std::size_t maxmemsize = 0)
  {
    try
    {
      detail::requireManagedMemory();
    }
    catch(const std::runtime_error&)
    {
      return false;
    }
    initHeap(memsize, maxmemsize);
    return true;
  }

  /**
   * RAII owner for the global heap.
   *
   * Construction fails loudly if the heap is already active or no suitable
   * device is available; nested scopes are rejected instead of silently
   * destroying an outer heap. If destruction fails, the destructor logs the
   * error and terminates the process.
   */
  class heap_scope
  {
  public:
    explicit heap_scope(std::size_t memsize = 8U * 1024U * 1024U,
                        std::size_t maxmemsize = 0)
    {
      initHeap(memsize, maxmemsize);
      owns_ = true;
    }

    ~heap_scope() noexcept
    {
      if(!owns_)
        return;
      try
      {
        destroyHeap();
      }
      catch(const std::exception& error)
      {
        std::fprintf(stderr,
                     "cu_managed::heap_scope: failed to destroy the global "
                     "heap: %s\n",
                     error.what());
        std::terminate();
      }
      catch(...)
      {
        std::fprintf(stderr,
                     "cu_managed::heap_scope: failed to destroy the global "
                     "heap: unknown error\n");
        std::terminate();
      }
    }

    heap_scope(const heap_scope&) = delete;
    heap_scope& operator=(const heap_scope&) = delete;

    bool active() const noexcept { return owns_; }

  private:
    bool owns_ = false;
  };

  /** Read the device pointer to the currently active global heap. */
  __host__ inline heap_t* readDeviceHeap()
  {
    heap_t* heap = nullptr;
    CUDA_CHECKED_CALL(cudaMemcpyFromSymbol(
        &heap, detail::deviceHeap, sizeof(heap), 0, cudaMemcpyDeviceToHost));
    return heap;
  }

  /** Install a device pointer for the global heap. Mostly useful for tests and
   * explicit local-heap scopes. */
  __host__ inline void writeDeviceHeap(heap_t* heap)
  {
    CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
        detail::deviceHeap, &heap, sizeof(heap), 0, cudaMemcpyHostToDevice));
  }

  /**
   * Temporarily redirect device new/delete to a local heap.
   *
   * The local heap must have exactly the global heap_t type because the
   * replacement operators are compiled against one symbol type. The previous
   * device heap is restored when the scope ends. This is process/device-wide
   * state, not a per-thread setting; do not use concurrent scopes. If
   * restoring the previous heap fails, the destructor terminates the process.
   */
  class device_heap_scope
  {
  public:
    __host__ explicit device_heap_scope(heap_t& heap)
    {
      const int current = detail::currentDevice();
      if(heap.device() != current)
        throw std::logic_error(
            "cu_managed::device_heap_scope: the heap belongs to a different "
            "CUDA device");
      device_ = current;
      previous_ = readDeviceHeap();
      writeDeviceHeap(&heap);
    }

    ~device_heap_scope() noexcept
    {
      int current = -1;
      if(cudaGetDevice(&current) != cudaSuccess || current != device_)
      {
        cudaGetLastError();
        std::fprintf(stderr,
                     "cu_managed::device_heap_scope: the current device "
                     "changed before the scope was restored\n");
        std::terminate();
      }
      try
      {
        writeDeviceHeap(previous_);
      }
      catch(const std::exception& error)
      {
        std::fprintf(stderr,
                     "cu_managed::device_heap_scope: failed to restore the "
                     "previous device heap: %s\n",
                     error.what());
        std::terminate();
      }
      catch(...)
      {
        std::fprintf(stderr,
                     "cu_managed::device_heap_scope: failed to restore the "
                     "previous device heap: unknown error\n");
        std::terminate();
      }
    }

    device_heap_scope(const device_heap_scope&) = delete;
    device_heap_scope& operator=(const device_heap_scope&) = delete;

  private:
    heap_t* previous_ = nullptr;
    int device_ = -1;
  };

  __device__ inline void* allocDevice(std::size_t count)
  {
    if(!heap_config::large_allocations &&
       count > static_cast<std::size_t>(UINT32_MAX))
      __trap();
    const std::size_t bytes = count == 0 ? 1 : count;
    if(detail::deviceHeap == nullptr)
      __trap();
    void* ptr = detail::deviceHeap->alloc(bytes);
    if(ptr == nullptr)
      __trap();
    return ptr;
  }

  __device__ inline void freeDevice(void* ptr)
  {
    if(ptr != nullptr && detail::deviceHeap != nullptr)
      detail::deviceHeap->dealloc(ptr);
  }

  // Canonical allocation vocabulary. allocate() throws bad_alloc on the host
  // and traps on the device; the raw ManagedHeap::alloc() remains the
  // non-throwing primitive that returns nullptr.
  __host__ __device__ inline void* allocate(std::size_t bytes)
  {
#if defined(__CUDA_ARCH__)
    return allocDevice(bytes);
#else
    if(!heap_config::large_allocations &&
       bytes > static_cast<std::size_t>(UINT32_MAX))
      throw std::bad_alloc();
    if(detail::hostHeap == nullptr)
      throw std::bad_alloc();
    if(!detail::onHeapDevice())
      throw std::logic_error(
          "cu_managed: the global heap belongs to a different CUDA device");
    void* ptr = detail::hostHeap->alloc(bytes);
    if(ptr == nullptr)
      throw std::bad_alloc();
    return ptr;
#endif
  }

  __host__ __device__ inline void deallocate(void* ptr)
  {
#if defined(__CUDA_ARCH__)
    freeDevice(ptr);
#else
    if(ptr != nullptr && detail::hostHeap != nullptr)
    {
      if(!detail::onHeapDevice())
        throw std::logic_error(
            "cu_managed: the global heap belongs to a different CUDA device");
      detail::hostHeap->dealloc(ptr);
    }
#endif
  }

  // Portable non-throwing layer. These functions never throw and never trap:
  // they return nullptr on allocation failure and do nothing for a null
  // pointer. They are the APIs to use when the caller must recover.
  __host__ __device__ inline void* try_allocate(std::size_t bytes) noexcept
  {
    if(bytes == 0)
      bytes = 1;
    if(!heap_config::large_allocations &&
       bytes > static_cast<std::size_t>(UINT32_MAX))
      return nullptr;

#if defined(__CUDA_ARCH__)
    if(detail::deviceHeap == nullptr)
      return nullptr;
    return detail::deviceHeap->alloc(bytes);
#else
    if(detail::hostHeap == nullptr || !detail::onHeapDevice())
      return nullptr;
    try
    {
      return detail::hostHeap->alloc(bytes);
    }
    catch(...)
    {
      return nullptr;
    }
#endif
  }

  __host__ __device__ inline void try_deallocate(void* ptr) noexcept
  {
    if(ptr == nullptr)
      return;
#if defined(__CUDA_ARCH__)
    if(detail::deviceHeap != nullptr)
      detail::deviceHeap->dealloc(ptr);
#else
    if(detail::hostHeap != nullptr)
    {
      if(!detail::onHeapDevice())
        return;
      try
      {
        detail::hostHeap->dealloc(ptr);
      }
      catch(...)
      {
      }
    }
#endif
  }

  // Explicit device-side convenience layer. These functions are __device__
  // only, so host code cannot accidentally select the trapping behavior.
  namespace device
  {
    __device__ inline void* allocate(std::size_t bytes)
    {
      return cu_managed::allocate(bytes);
    }

    __device__ inline void deallocate(void* ptr) noexcept
    {
      cu_managed::deallocate(ptr);
    }

    __device__ inline void* try_allocate(std::size_t bytes) noexcept
    {
      return cu_managed::try_allocate(bytes);
    }

    __device__ inline void try_deallocate(void* ptr) noexcept
    {
      cu_managed::try_deallocate(ptr);
    }
  } // namespace device

  // Canonical constructed array helpers. They allocate raw storage, default-
  // construct every element, store the element count in a header, and destroy
  // the elements on deallocation. The header is identical on host and device,
  // so host/device cross-deletion is safe.
  template<class T>
  __host__ __device__ T* allocate_array(std::size_t count)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "T requires more alignment than the managed heap provides");
    if(count > static_cast<std::size_t>(UINT32_MAX) ||
       (!heap_config::large_allocations &&
        count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T)) ||
       count > (std::numeric_limits<std::size_t>::max() - array_header_bytes<T>()) / sizeof(T))
    {
#if defined(__CUDA_ARCH__)
      __trap();
#else
      throw std::bad_alloc();
#endif
    }

    constexpr std::size_t header = array_header_bytes<T>();
    void* base = allocate(header + count * sizeof(T));
    *static_cast<std::uint32_t*>(base) = static_cast<std::uint32_t>(count);
    T* data = reinterpret_cast<T*>(static_cast<char*>(base) + header);

#if defined(__CUDA_ARCH__)
    for(std::size_t i = 0; i < count; ++i)
      ::new (static_cast<void*>(data + i)) T;
#else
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
#endif
    return data;
  }

  template<class T>
  __host__ __device__ void deallocate_array(T* ptr)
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

  // Raw array storage without constructors or a count header.
  template<class T>
  __host__ __device__ T* allocate_raw_array(std::size_t count)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "T requires more alignment than the managed heap provides");
    if(count > static_cast<std::size_t>(UINT32_MAX) ||
       (!heap_config::large_allocations &&
        count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T)))
    {
#if defined(__CUDA_ARCH__)
      __trap();
#else
      throw std::bad_alloc();
#endif
    }
    return static_cast<T*>(allocate(count * sizeof(T)));
  }

  template<class T>
  __host__ __device__ void deallocate_raw_array(T* ptr)
  {
    deallocate(ptr);
  }

  // Explicit-heap allocation helpers. The heap object must be device-accessible
  // when these are called from device code (allocate the heap with create()).
  template<class Heap>
  __host__ __device__ inline void* allocate_on(Heap& heap, std::size_t bytes)
  {
#if !defined(__CUDA_ARCH__)
    if(heap.device() != detail::currentDevice())
      throw std::logic_error(
          "cu_managed::allocate_on: the heap belongs to a different CUDA "
          "device");
#endif
    if(!Heap::supports_large_allocations &&
       bytes > static_cast<std::size_t>(UINT32_MAX))
    {
#if defined(__CUDA_ARCH__)
      __trap();
#else
      throw std::bad_alloc();
#endif
    }
    void* ptr = heap.alloc(bytes);
    if(ptr == nullptr)
    {
#if defined(__CUDA_ARCH__)
      __trap();
#else
      throw std::bad_alloc();
#endif
    }
    return ptr;
  }

  template<class Heap>
  __host__ __device__ inline void* allocate_on(Heap* heap, std::size_t bytes)
  {
    return allocate_on(*heap, bytes);
  }

  template<class Heap>
  __host__ __device__ inline void deallocate_on(Heap& heap, void* ptr)
  {
    if(ptr == nullptr)
      return;
#if !defined(__CUDA_ARCH__)
    if(heap.device() != detail::currentDevice())
      throw std::logic_error(
          "cu_managed::deallocate_on: the heap belongs to a different CUDA "
          "device");
#endif
    heap.dealloc(ptr);
  }

  template<class Heap>
  __host__ __device__ inline void deallocate_on(Heap* heap, void* ptr)
  {
    deallocate_on(*heap, ptr);
  }

  template<class T, class Heap>
  __host__ __device__ T* allocate_array_on(Heap& heap, std::size_t count)
  {
    using HeapType = std::remove_reference_t<Heap>;
    static_assert(alignof(T) <= HeapType::alignment(),
                  "T requires more alignment than the heap provides");
    if(count > static_cast<std::size_t>(UINT32_MAX) ||
       (!Heap::supports_large_allocations &&
        count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T)) ||
       count > (std::numeric_limits<std::size_t>::max() - array_header_bytes<T>()) / sizeof(T))
    {
#if defined(__CUDA_ARCH__)
      __trap();
#else
      throw std::bad_alloc();
#endif
    }

    constexpr std::size_t header = array_header_bytes<T>();
    void* base = allocate_on(heap, header + count * sizeof(T));
    *static_cast<std::uint32_t*>(base) = static_cast<std::uint32_t>(count);
    T* data = reinterpret_cast<T*>(static_cast<char*>(base) + header);

#if defined(__CUDA_ARCH__)
    for(std::size_t i = 0; i < count; ++i)
      ::new (static_cast<void*>(data + i)) T;
#else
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
      deallocate_on(heap, base);
      throw;
    }
#endif
    return data;
  }

  template<class T, class Heap>
  __host__ __device__ T* allocate_array_on(Heap* heap, std::size_t count)
  {
    return allocate_array_on<T>(*heap, count);
  }

  template<class T, class Heap>
  __host__ __device__ void deallocate_array_on(Heap& heap, T* ptr)
  {
    if(ptr == nullptr)
      return;
    constexpr std::size_t header = array_header_bytes<T>();
    void* base = static_cast<void*>(reinterpret_cast<char*>(ptr) - header);
    const std::uint32_t count = *static_cast<std::uint32_t*>(base);
    for(std::size_t i = 0; i < count; ++i)
      ptr[i].~T();
    deallocate_on(heap, base);
  }

  template<class T, class Heap>
  __host__ __device__ void deallocate_array_on(Heap* heap, T* ptr)
  {
    deallocate_array_on(*heap, ptr);
  }


} // namespace cu_managed
