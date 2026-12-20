// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_managed/host.hpp>
#include <cu_managed/heap_config.hpp>
#ifdef __CUDACC__
#include "global_heap.cuh"
#else
namespace cu_managed
{
#if defined(__clang__)
  inline constexpr std::size_t arrayCookieOverhead = 0;
#else
  inline constexpr std::size_t arrayCookieOverhead = heap_config::dataAlignment;
#endif
}
#endif

#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#endif

#include <cstddef>
#include <cstdint>
#include <limits>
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
      size = size == 0 ? 1u : size;   // unique non-null for new(0)
#if defined(__CUDA_ARCH__)
      return cu_managed::allocate(size);
#else
      void* ptr = cu_managed::host::allocate_or_malloc(size);
      if(ptr == nullptr)
        throw std::bad_alloc();
      return ptr;
#endif
    }

    __host__ __device__ static void* operator new[](std::size_t size)
    {
      if(size > std::numeric_limits<std::size_t>::max()
                  - cu_managed::arrayCookieOverhead)
      {
#if defined(__CUDA_ARCH__)
        __trap();
#else
        throw std::bad_alloc();
#endif
      }

      char* base;
#if defined(__CUDA_ARCH__)
      base = static_cast<char*>(
          cu_managed::allocate(size + cu_managed::arrayCookieOverhead));
#else
      base = static_cast<char*>(
          cu_managed::host::allocate_or_malloc(size + cu_managed::arrayCookieOverhead));
      if(base == nullptr)
        throw std::bad_alloc();
#endif
      return base + cu_managed::arrayCookieOverhead;
    }

    __host__ __device__ static void operator delete(void* ptr) noexcept
    {
      if(ptr == nullptr)
        return;
#if defined(__CUDA_ARCH__)
      cu_managed::freeDevice(ptr);
#else
      cu_managed::host::deallocate_or_free(ptr);
#endif
    }

    __host__ __device__ static void operator delete[](void* ptr) noexcept
    {
      if(ptr == nullptr)
        return;
      char* base = static_cast<char*>(ptr) - cu_managed::arrayCookieOverhead;
#if defined(__CUDA_ARCH__)
      cu_managed::freeDevice(base);
#else
      cu_managed::host::deallocate_or_free(base);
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

  /** Deleter that destroys an object and returns storage to an explicit heap. */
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

  /** Host-only unique owner backed by an explicit local heap. */
  template<class T, class Heap>
  using host_unique_ptr_on = std::unique_ptr<T, heap_deleter<T, Heap>>;

  /** Deleter for objects owned by the global managed heap. */
  template<class T>
  struct host_unique_deleter
  {
    __host__ void operator()(T* ptr) const noexcept
    {
      if(ptr == nullptr)
        return;
      ptr->~T();
      cu_managed::host::deallocate(ptr);
    }
  };

  /** Host-owned unique pointer to managed storage. */
  template<class T>
  using host_unique_ptr = std::unique_ptr<T, host_unique_deleter<T>>;

  /**
   * Construct a host-visible object in the global managed heap. The returned
   * unique_ptr owns the object and must outlive any asynchronous kernel that
   * uses it. Device code cannot call this helper.
   */
  template<class T, class... Args>
  __host__ host_unique_ptr<T> make_host_unique(Args&&... args)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "T requires more alignment than the managed heap provides");

    if(sizeof(T) > static_cast<std::size_t>(UINT32_MAX))
      throw std::bad_alloc();
    if(!cu_managed::host::heapInitialized())
      throw std::bad_alloc();

    void* memory = cu_managed::host::allocate(
        static_cast<std::uint32_t>(sizeof(T)));
    if(memory == nullptr)
      throw std::bad_alloc();

    try
    {
      T* object = ::new(memory) T(std::forward<Args>(args)...);
      return host_unique_ptr<T>(object);
    }
    catch(...)
    {
      cu_managed::host::deallocate(memory);
      throw;
    }
  }

#if defined(__CUDACC__)
  /**
   * Construct a host-visible object in an explicitly supplied heap instance.
   * Use this with a local heap created by the application.
   */
  template<class T, class Heap, class... Args>
  __host__ host_unique_ptr_on<T, Heap>
  make_host_unique_on(Heap& heap, Args&&... args)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "T requires more alignment than the managed heap provides");

    if(sizeof(T) > static_cast<std::size_t>(UINT32_MAX))
      throw std::bad_alloc();
    if(heap.device() != detail::currentDevice())
      throw std::logic_error(
          "cu_managed::make_host_unique_on: the heap belongs to a "
          "different CUDA device");

    void* memory = heap.alloc(sizeof(T));
    if(memory == nullptr)
      throw std::bad_alloc();

    try
    {
      T* object = ::new(memory) T(std::forward<Args>(args)...);
      return host_unique_ptr_on<T, Heap>(
          object, heap_deleter<T, Heap>{&heap});
    }
    catch(...)
    {
      heap.dealloc(memory);
      throw;
    }
  }
#endif



}
