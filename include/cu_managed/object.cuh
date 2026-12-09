#pragma once

#include "global_heap.cuh"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>

namespace cu_managed
{
  /**
   * Base class for objects that should be allocated from the global managed
   * heap. Derived classes inherit the class-specific allocation functions, so
   * `new Derived` and `delete ptr` use the managed heap automatically.
   *
   * The destructor is protected and non-virtual: deleting through an `Object*`
   * is intentionally not supported. Delete through the concrete type (or add a
   * virtual destructor in the derived hierarchy if polymorphic deletion is
   * required).
   *
   * Allocation alignment follows the heap's configured CMH_DATA_ALIGNMENT
   * (16 bytes by default). Derived types requiring stronger alignment than the
   * configured heap alignment are not supported by these operators.
   *
   * The global heap must be initialized with cu_managed::initHeap() before
   * constructing either host or device objects. Device-side construction
   * requires RDC/device linking.
   */
  class Object
  {
  public:
    __host__ __device__ static void* operator new(std::size_t size)
    {
#if defined(__CUDA_ARCH__)
      if(size > static_cast<std::size_t>(UINT32_MAX))
        __trap();
      if(deviceHeap == nullptr)
        __trap();
      void* ptr = deviceHeap->alloc(size == 0 ? 1u : static_cast<uint32_t>(size));
      if(ptr == nullptr)
        __trap();
      return ptr;
#else
      if(size > static_cast<std::size_t>(UINT32_MAX))
        throw std::bad_alloc();
      if(hostHeap == nullptr)
        throw std::bad_alloc();
      void* ptr = hostHeap->alloc(size == 0 ? 1u : static_cast<uint32_t>(size));
      if(ptr == nullptr)
        throw std::bad_alloc();
      return ptr;
#endif
    }

    __host__ __device__ static void* operator new[](std::size_t size)
    {
#if defined(__CUDA_ARCH__)
      // nvcc writes the element-count cookie directly in front of the pointer
      // returned here, so reserve room for it (see arrayCookieOverhead).
      char* base = static_cast<char*>(Object::operator new(size + cu_managed::arrayCookieOverhead));
      return base + cu_managed::arrayCookieOverhead;
#else
      return Object::operator new(size);
#endif
    }

    __host__ __device__ static void operator delete(void* ptr) noexcept
    {
#if defined(__CUDA_ARCH__)
      if(ptr != nullptr && deviceHeap != nullptr)
        deviceHeap->dealloc(ptr);
#else
      if(ptr != nullptr && hostHeap != nullptr)
        hostHeap->dealloc(ptr);
#endif
    }

    __host__ __device__ static void operator delete[](void* ptr) noexcept
    {
#if defined(__CUDA_ARCH__)
      if(ptr != nullptr && deviceHeap != nullptr)
        deviceHeap->dealloc(static_cast<char*>(ptr) - cu_managed::arrayCookieOverhead);
#else
      Object::operator delete(ptr);
#endif
    }

    __host__ __device__ static void operator delete(void* ptr, std::size_t) noexcept
    {
      Object::operator delete(ptr);
    }

    __host__ __device__ static void operator delete[](void* ptr, std::size_t) noexcept
    {
      Object::operator delete[](ptr);
    }

  protected:
    __host__ __device__ Object() {}
    __host__ __device__ ~Object() {}
  };

  template<class T>
  struct managed_deleter
  {
    __host__ void operator()(T* ptr) const noexcept
    {
      if(ptr == nullptr)
        return;
      ptr->~T();
      if(hostHeap != nullptr)
        hostHeap->dealloc(ptr);
    }
  };

  /**
   * Construct a host-visible object in the global managed heap. The returned
   * unique_ptr owns the object and must outlive any asynchronous kernel that
   * uses it. Device code cannot call this helper.
   */
  template<class T, class... Args>
  __host__ std::unique_ptr<T, managed_deleter<T>> make_managed(Args&&... args)
  {
    static_assert(alignof(T) <= CMH_DATA_ALIGNMENT,
                  "T requires more alignment than the managed heap provides");

    if(sizeof(T) > static_cast<std::size_t>(UINT32_MAX))
      throw std::bad_alloc();
    if(hostHeap == nullptr)
      throw std::bad_alloc();

    void* memory = hostHeap->alloc(static_cast<uint32_t>(sizeof(T)));
    if(memory == nullptr)
      throw std::bad_alloc();

    try
    {
      T* object = ::new(memory) T(std::forward<Args>(args)...);
      return std::unique_ptr<T, managed_deleter<T>>(object);
    }
    catch(...)
    {
      hostHeap->dealloc(memory);
      throw;
    }
  }
}
