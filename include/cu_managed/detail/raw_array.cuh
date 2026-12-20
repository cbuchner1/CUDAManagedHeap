// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Runtime-sized unique ownership of uninitialized managed element storage.
// The allocation policy is selected explicitly; the default requires the
// managed heap, while host_malloc permits the same host fallback as
// allocate_raw.

#include <cu_managed/detail/allocation.cuh>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#endif

namespace cu_managed
{
  /**
   * Runtime-sized unique ownership of uninitialized element storage.
   *
   * The allocation policy is an explicit template parameter. The default
   * allocation_fallback::none requires the managed heap; host_malloc permits
   * the host fallback used by allocate_raw(). Elements are not constructed by
   * this class; construct and destroy them explicitly.
   */
  template<class T, allocation_fallback Fallback = allocation_fallback::none>
  class managed_raw_array
  {
  public:
    __host__ __device__ managed_raw_array() noexcept {}

    __host__ __device__ explicit managed_raw_array(std::size_t count)
    {
      allocate(count);
    }

    managed_raw_array(const managed_raw_array&) = delete;
    managed_raw_array& operator=(const managed_raw_array&) = delete;

    __host__ __device__ managed_raw_array(managed_raw_array&& other) noexcept
        : allocation_(std::move(other.allocation_)), size_(other.size_)
    {
      other.size_ = 0;
    }

    __host__ __device__ managed_raw_array& operator=(
        managed_raw_array&& other) noexcept
    {
      if(this != &other)
      {
        allocation_ = std::move(other.allocation_);
        size_ = other.size_;
        other.size_ = 0;
      }
      return *this;
    }

    __host__ __device__ ~managed_raw_array()
    {
      reset();
    }

    __host__ __device__ T* data() noexcept
    {
      return static_cast<T*>(allocation_.get());
    }

    __host__ __device__ const T* data() const noexcept
    {
      return static_cast<const T*>(allocation_.get());
    }

    __host__ __device__ std::size_t size() const noexcept { return size_; }
    __host__ __device__ bool empty() const noexcept { return size_ == 0; }
    __host__ __device__ explicit operator bool() const noexcept
    {
      return static_cast<bool>(allocation_);
    }

    __host__ __device__ raw_allocation release() noexcept
    {
      size_ = 0;
      return allocation_.release();
    }

    __host__ __device__ void reset() noexcept
    {
      allocation_.reset();
      size_ = 0;
    }

    __host__ __device__ void swap(managed_raw_array& other) noexcept
    {
      allocation_.swap(other.allocation_);
      std::size_t size = size_;
      size_ = other.size_;
      other.size_ = size;
    }

  private:
    __host__ __device__ void allocate(std::size_t count)
    {
      static_assert(is_supported_allocation_v<T, Fallback>,
                    "T's alignment is not supported by the selected allocation policy");
      if(count == 0)
        return;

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

      allocation_.reset(allocate_raw<Fallback>(
          count * sizeof(T), alignof(T)));
      size_ = count;
    }

    managed_raw_allocation allocation_;
    std::size_t size_ = 0;
  };

  /** Allocate uninitialized element storage with the selected fallback policy. */
  template<class T, allocation_fallback Fallback = allocation_fallback::none>
  __host__ __device__ managed_raw_array<T, Fallback> make_managed_raw_array(
      std::size_t count)
  {
    return managed_raw_array<T, Fallback>(count);
  }
} // namespace cu_managed
