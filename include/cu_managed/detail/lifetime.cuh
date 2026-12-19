#pragma once

// Portable host/device object-lifetime helpers. These avoid relying on
// std::construct_at / std::destroy_at being device-callable.

#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#endif

#include <new>
#include <type_traits>
#include <utility>

namespace cu_managed
{
  template<class T, class... Args>
  __host__ __device__ T* construct_at(T* location, Args&&... args)
  {
    return ::new (static_cast<void*>(location)) T(std::forward<Args>(args)...);
  }

  // Default-initialize in raw storage. Unlike construct_at(location), this does
  // not value-initialize trivial types (for example, an int remains
  // uninitialized). Use this for container element storage.
  template<class T>
  __host__ __device__ T* default_construct_at(T* location)
  {
    return ::new (static_cast<void*>(location)) T;
  }

  template<class T>
  __host__ __device__ void destroy_at(T* location) noexcept
  {
    location->~T();
  }

  template<class T>
  __host__ __device__ void destroy_range(T* first, T* last) noexcept
  {
    while(first != last)
    {
      cu_managed::destroy_at(first);
      ++first;
    }
  }

  // Relocate an object into raw storage using move when that is safe for the
  // strong exception guarantee, otherwise copy. This mirrors the usual vector
  // relocation policy.
  template<class T>
  __host__ __device__ void relocate_construct(T* destination, T& source)
  {
    if constexpr(std::is_nothrow_move_constructible<T>::value ||
                 !std::is_copy_constructible<T>::value)
    {
      cu_managed::construct_at(destination, std::move(source));
    }
    else
    {
      cu_managed::construct_at(destination, source);
    }
  }
} // namespace cu_managed
