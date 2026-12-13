#pragma once

#include <cuda_runtime.h>

#include "allocator.cuh"
#include "config.hpp"
#include "heap_config.hpp"

#include <cstddef>
#include <cstdint>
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
  using heap_t = AllocatorFor<heap_config>;

  static_assert(std::is_same_v<heap_t, AllocatorFor<heap_config>>,
                "global heap type must match the selected configuration");

  // nvcc's device array-new stores the element count in an 8-byte cookie in
  // front of the pointer. The array forms of new/delete reserve one alignment
  // unit so the cookie cannot overwrite the preceding heap chunk.
  inline constexpr std::size_t arrayCookieOverhead = heap_config::dataAlignment;

  // One host and one device pointer for the whole device-linked program.
  inline heap_t* hostHeap = nullptr;
  inline __device__ heap_t* deviceHeap = nullptr;

  // Sizes of the last initialized pool, used by reinitHeap().
  inline std::size_t heapSize = 0;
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
      if(hostHeap != nullptr)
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

      if(maxmemsize == 0)
        maxmemsize = availableDeviceMemory();
      if(maxmemsize < memsize)
        maxmemsize = memsize;

      try
      {
        hostHeap = createHeap(memsize, maxmemsize);
      }
      catch(const CUDA::error&)
      {
        if(maxmemsize == memsize)
          throw;
        maxmemsize = memsize;
        hostHeap = createHeap(memsize, maxmemsize);
      }

      try
      {
        CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
            deviceHeap, &hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
      }
      catch(...)
      {
        delete hostHeap;
        hostHeap = nullptr;
        throw;
      }

      heapSize = memsize;
      heapMaxSize = maxmemsize;
      initializedConfigSignature() = signature;
    }

    inline void destroyHeapLocked()
    {
      if(hostHeap == nullptr)
        return;

      CUDA_CHECKED_CALL(cudaDeviceSynchronize());
      delete hostHeap;
      hostHeap = nullptr;
      CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
          deviceHeap, &hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
    }
  } // namespace detail

  __host__ inline void initHeap(std::size_t memsize = 8U * 1024U * 1024U,
                                std::size_t maxmemsize = 0)
  {
    detail::requireManagedMemory();
    std::lock_guard<std::mutex> lock(detail::heapMutex());
    detail::initHeapLocked(memsize, maxmemsize);
  }

  __host__ inline void destroyHeap()
  {
    std::lock_guard<std::mutex> lock(detail::heapMutex());
    detail::destroyHeapLocked();
  }

  __host__ inline void reinitHeap()
  {
    std::lock_guard<std::mutex> lock(detail::heapMutex());
    const std::size_t memsize = heapSize != 0 ? heapSize : 8U * 1024U * 1024U;
    const std::size_t maxmemsize = heapMaxSize;
    detail::destroyHeapLocked();
    detail::initHeapLocked(memsize, maxmemsize);
  }

  // Initialize only if a usable device is available. Unlike initHeap(), this
  // reports unavailability instead of throwing.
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

  // RAII owner for the global heap. Construction fails loudly if the heap is
  // already active or no suitable device is available; nested scopes are
  // therefore rejected instead of silently destroying an outer heap.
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
      catch(...)
      {
        // A destructor must not throw. Explicit destroyHeap() reports errors.
      }
    }

    heap_scope(const heap_scope&) = delete;
    heap_scope& operator=(const heap_scope&) = delete;

    bool active() const noexcept { return owns_; }

  private:
    bool owns_ = false;
  };

  __host__ inline heap_t* readDeviceHeap()
  {
    heap_t* heap = nullptr;
    CUDA_CHECKED_CALL(cudaMemcpyFromSymbol(
        &heap, deviceHeap, sizeof(heap), 0, cudaMemcpyDeviceToHost));
    return heap;
  }

  __host__ inline void writeDeviceHeap(heap_t* heap)
  {
    CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
        deviceHeap, &heap, sizeof(heap), 0, cudaMemcpyHostToDevice));
  }

  // Temporarily redirects the device new/delete replacements to a local heap.
  // The local heap must have exactly the global heap_t type, because the
  // replacement operators are compiled against one symbol type. The previous
  // device heap is restored when the scope ends. This is process/device-wide
  // state, not a per-thread setting, so do not use concurrent scopes.
  class device_heap_scope
  {
  public:
    __host__ explicit device_heap_scope(heap_t& heap)
        : previous_(readDeviceHeap())
    {
      writeDeviceHeap(&heap);
    }

    ~device_heap_scope() noexcept
    {
      try
      {
        writeDeviceHeap(previous_);
      }
      catch(...)
      {
      }
    }

    device_heap_scope(const device_heap_scope&) = delete;
    device_heap_scope& operator=(const device_heap_scope&) = delete;

  private:
    heap_t* previous_ = nullptr;
  };

  __device__ inline void* allocDevice(std::size_t count)
  {
    if(count > static_cast<std::size_t>(UINT32_MAX))
      __trap();
    const std::uint32_t bytes =
        count == 0 ? 1u : static_cast<std::uint32_t>(count);
    if(deviceHeap == nullptr)
      __trap();
    void* ptr = deviceHeap->alloc(bytes);
    if(ptr == nullptr)
      __trap();
    return ptr;
  }

  __device__ inline void freeDevice(void* ptr)
  {
    if(ptr != nullptr && deviceHeap != nullptr)
      deviceHeap->dealloc(ptr);
  }

  // Canonical allocation vocabulary. allocate() throws bad_alloc on the host
  // and traps on the device; the raw ManagedHeap::alloc() remains the
  // non-throwing primitive that returns nullptr.
  __host__ __device__ inline void* allocate(std::size_t bytes)
  {
#if defined(__CUDA_ARCH__)
    return allocDevice(bytes);
#else
    if(bytes > static_cast<std::size_t>(UINT32_MAX))
      throw std::bad_alloc();
    if(hostHeap == nullptr)
      throw std::bad_alloc();
    void* ptr = hostHeap->alloc(bytes);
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
    if(ptr != nullptr && hostHeap != nullptr)
      hostHeap->dealloc(ptr);
#endif
  }

  // Element count header for allocate_array()/deallocate_array(). It is large
  // enough to hold the 32-bit count and to keep the payload aligned for T.
  template<class T>
  constexpr std::size_t array_header_bytes()
  {
    constexpr std::size_t minimum = sizeof(std::uint32_t) > alignof(T)
        ? sizeof(std::uint32_t)
        : alignof(T);
    return (minimum + alignof(T) - 1) / alignof(T) * alignof(T);
  }

  // Canonical constructed array helpers. They allocate raw storage, default-
  // construct every element, store the element count in a header, and destroy
  // the elements on deallocation. The header is identical on host and device,
  // so host/device cross-deletion is safe.
  template<class T>
  __host__ __device__ T* allocate_array(std::size_t count)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "T requires more alignment than the managed heap provides");
    if(count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T))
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
    if(count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T))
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
    if(bytes > static_cast<std::size_t>(UINT32_MAX))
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
    if(ptr != nullptr)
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
    if(count > static_cast<std::size_t>(UINT32_MAX) / sizeof(T))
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

  // Deprecated aliases retained for source compatibility.
  [[deprecated("use cu_managed::allocate")]]
  __host__ __device__ inline void* alloc(std::size_t bytes)
  {
    return allocate(bytes);
  }

  [[deprecated("use cu_managed::deallocate")]]
  __host__ __device__ inline void dealloc(void* ptr)
  {
    deallocate(ptr);
  }

  template<class T>
  [[deprecated("use cu_managed::allocate_raw_array")]]
  __host__ __device__ T* alloc_array(std::size_t count)
  {
    return allocate_raw_array<T>(count);
  }

  template<class T>
  [[deprecated("use cu_managed::deallocate_raw_array")]]
  __host__ __device__ void dealloc_array(T* ptr)
  {
    deallocate_raw_array(ptr);
  }

  template<class T>
  [[deprecated("use cu_managed::allocate_array")]]
  __host__ __device__ T* new_array(std::size_t count)
  {
    return allocate_array<T>(count);
  }

  template<class T>
  [[deprecated("use cu_managed::deallocate_array")]]
  __host__ __device__ void delete_array(T* ptr)
  {
    deallocate_array(ptr);
  }
} // namespace cu_managed
