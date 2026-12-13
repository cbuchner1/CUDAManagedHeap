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
   * Allocation alignment follows the configured heap alignment
   * (cu_managed::heap_config::dataAlignment, 16 bytes by default). Derived
   * types requiring stronger alignment than the configured heap alignment are
   * not supported by these operators.
   *
   * These operators apply only to the allocation of the object itself. A
   * `new OtherType` inside a member function uses OtherType's allocator (or the
   * global allocation function); class-specific operators do not propagate to
   * member allocations.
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
      return cu_managed::allocate(size == 0 ? 1u : size);
    }

    __host__ __device__ static void* operator new[](std::size_t size)
    {
      // Reserve the same cookie slot on host and device. nvcc writes its
      // element-count cookie in front of the device array pointer; using the
      // same offset on the host makes host/device cross-deletion safe.
      char* base = static_cast<char*>(
          cu_managed::allocate(size + cu_managed::arrayCookieOverhead));
      return base + cu_managed::arrayCookieOverhead;
    }

    __host__ __device__ static void operator delete(void* ptr) noexcept
    {
      cu_managed::deallocate(ptr);
    }

    __host__ __device__ static void operator delete[](void* ptr) noexcept
    {
      if(ptr != nullptr)
        cu_managed::deallocate(
            static_cast<char*>(ptr) - cu_managed::arrayCookieOverhead);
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

  template<class T, class Heap>
  struct heap_deleter
  {
    Heap* heap = nullptr;

    __host__ void operator()(T* ptr) const noexcept
    {
      if(ptr == nullptr)
        return;
      ptr->~T();
      if(heap != nullptr)
        heap->dealloc(ptr);
    }
  };

  template<class T>
  struct managed_deleter
  {
    __host__ void operator()(T* ptr) const noexcept
    {
      if(ptr == nullptr)
        return;
      ptr->~T();
      cu_managed::deallocate(ptr);
    }
  };

  /**
   * Construct a host-visible object in the global managed heap. The returned
   * unique_ptr owns the object and must outlive any asynchronous kernel that
   * uses it. Device code cannot call this helper.
   */
  template<class T, class... Args>
  __host__ std::unique_ptr<T, managed_deleter<T>> make(Args&&... args)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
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

  /**
   * Construct a host-visible object in an explicitly supplied heap instance.
   * Use this with a local heap created by the application; make() is
   * hard-wired to the process-wide cu_managed::hostHeap.
   */
  template<class T, class Heap, class... Args>
  __host__ std::unique_ptr<T, heap_deleter<T, Heap>>
  make_on(Heap& heap, Args&&... args)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "T requires more alignment than the managed heap provides");

    if(sizeof(T) > static_cast<std::size_t>(UINT32_MAX))
      throw std::bad_alloc();

    void* memory = heap.alloc(sizeof(T));
    if(memory == nullptr)
      throw std::bad_alloc();

    try
    {
      T* object = ::new(memory) T(std::forward<Args>(args)...);
      return std::unique_ptr<T, heap_deleter<T, Heap>>(
          object, heap_deleter<T, Heap>{&heap});
    }
    catch(...)
    {
      heap.dealloc(memory);
      throw;
    }
  }

  // Deprecated aliases retained for source compatibility.
  template<class T, class... Args>
  [[deprecated("use cu_managed::make")]]
  __host__ std::unique_ptr<T, managed_deleter<T>> make_managed(Args&&... args)
  {
    return make<T>(std::forward<Args>(args)...);
  }

  template<class T, class Heap, class... Args>
  [[deprecated("use cu_managed::make_on")]]
  __host__ std::unique_ptr<T, heap_deleter<T, Heap>>
  make_managed_on(Heap& heap, Args&&... args)
  {
    return make_on<T>(heap, std::forward<Args>(args)...);
  }
}
