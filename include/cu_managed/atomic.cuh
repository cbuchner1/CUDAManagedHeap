// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Host/device system-scope atomic reference. This is the single public
// system-scope facade used by the mutex, managed reference counters, and
// allocator metadata wrappers.
//
// Local=true (the default) uses cuda::atomic_ref on device and honors the
// supplied memory orders; it also supports device-local storage. Local=false is
// the relaxed direct-intrinsic mode for allocator metadata: it requires an
// unsigned integral type, ignores memory_order, and is not for device-local
// storage. Host operations always use std::atomic_ref.
//
// Device-scope reference counters in detail/managed_ptr.cuh and the allocator's
// shared-memory warp counter intentionally remain outside this system-scope
// facade.

#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#endif

#if defined(__CUDACC__)
#include <cuda/atomic>
#include <cuda_runtime.h>
#endif

#include <atomic>
#include <type_traits>

namespace cu_managed
{
  namespace atomic_detail
  {
#if defined(__CUDA_ARCH__)
    __device__ inline cuda::memory_order to_cuda(std::memory_order order) noexcept
    {
      switch(order)
      {
      case std::memory_order_relaxed:
        return cuda::memory_order_relaxed;
      case std::memory_order_consume:
        return cuda::memory_order_consume;
      case std::memory_order_acquire:
        return cuda::memory_order_acquire;
      case std::memory_order_release:
        return cuda::memory_order_release;
      case std::memory_order_acq_rel:
        return cuda::memory_order_acq_rel;
      case std::memory_order_seq_cst:
      default:
        return cuda::memory_order_seq_cst;
      }
    }
#endif
  } // namespace atomic_detail

  /**
   * Host/device system-scope atomic reference.
   *
   * The default Local=true mode uses std::atomic_ref on the host and
   * cuda::atomic_ref with system scope on the device. Memory-order arguments
   * are honored, and device-local storage is supported.
   *
   * Local=false is the narrow allocator metadata mode: it requires an unsigned
   * integral type and ignores memory-order arguments. Use system_fence() when
   * explicit ordering is required.
   *
   * T must be trivially copyable. The fetch_* operations require an integral T.
   */
  template<class T, bool Local = true>
  class system_atomic_ref
  {
    static_assert(std::is_trivially_copyable_v<T>,
                  "system_atomic_ref requires a trivially copyable type");
    static_assert(Local || std::is_unsigned_v<T>,
                  "system_atomic_ref<T, false> requires an unsigned integral type");

  public:
    using value_type = T;

    __host__ __device__ explicit system_atomic_ref(T& value) noexcept
        : value_(&value)
    {
    }

    /** Atomically load the current value. */
    __host__ __device__ T load(
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.load(atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.load(cuda::memory_order_relaxed);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.load(order);
#endif
    }

    /** Atomically replace the current value. */
    __host__ __device__ void store(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        ref.store(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        ref.store(value, cuda::memory_order_relaxed);
      }
#else
      std::atomic_ref<T> ref(*value_);
      ref.store(value, order);
#endif
    }

    /** Atomically replace the value and return the previous value. */
    __host__ __device__ T exchange(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.exchange(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicExch_system(value_, value);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.exchange(value, order);
#endif
    }

    /** Weak compare-exchange; on failure expected is updated with the observed value. */
    __host__ __device__ bool compare_exchange_weak(
        T& expected, T desired,
        std::memory_order success = std::memory_order_seq_cst,
        std::memory_order failure = std::memory_order_seq_cst) const noexcept
    {
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.compare_exchange_weak(
            expected, desired, atomic_detail::to_cuda(success),
            atomic_detail::to_cuda(failure));
      }
      else
      {
        (void)success;
        (void)failure;
        const T old = atomicCAS_system(value_, expected, desired);
        if(old == expected)
          return true;
        expected = old;
        return false;
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.compare_exchange_weak(expected, desired, success, failure);
#endif
    }

    /** Strong compare-exchange; on failure expected is updated with the observed value. */
    __host__ __device__ bool compare_exchange_strong(
        T& expected, T desired,
        std::memory_order success = std::memory_order_seq_cst,
        std::memory_order failure = std::memory_order_seq_cst) const noexcept
    {
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.compare_exchange_strong(
            expected, desired, atomic_detail::to_cuda(success),
            atomic_detail::to_cuda(failure));
      }
      else
      {
        (void)success;
        (void)failure;
        const T old = atomicCAS_system(value_, expected, desired);
        if(old == expected)
          return true;
        expected = old;
        return false;
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.compare_exchange_strong(expected, desired, success, failure);
#endif
    }

    /** Atomically add a value and return the previous value. */
    __host__ __device__ T fetch_add(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_add requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_add(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicAdd_system(value_, value);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.fetch_add(value, order);
#endif
    }

    /** Atomically subtract a value and return the previous value. */
    __host__ __device__ T fetch_sub(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_sub requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_sub(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicSub_system(value_, value);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.fetch_sub(value, order);
#endif
    }

    /** Atomically apply bitwise AND and return the previous value. */
    __host__ __device__ T fetch_and(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_and requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_and(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicAnd_system(value_, value);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.fetch_and(value, order);
#endif
    }

    /** Atomically apply bitwise OR and return the previous value. */
    __host__ __device__ T fetch_or(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_or requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_or(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicOr_system(value_, value);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.fetch_or(value, order);
#endif
    }

    /** Atomically apply bitwise XOR and return the previous value. */
    __host__ __device__ T fetch_xor(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_xor requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_xor(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicXor_system(value_, value);
      }
#else
      std::atomic_ref<T> ref(*value_);
      return ref.fetch_xor(value, order);
#endif
    }

    /** Atomically store the minimum of the current and supplied value. */
    __host__ __device__ T fetch_min(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_min requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_min(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicMin_system(value_, value);
      }
#else
      const std::memory_order load_order =
          order == std::memory_order_release ||
                  order == std::memory_order_acq_rel
              ? std::memory_order_acquire
              : order;
      T old = load(load_order);
      while(value < old)
      {
        if(compare_exchange_weak(old, value, order,
                                 std::memory_order_relaxed))
          break;
      }
      return old;
#endif
    }

    /** Atomically store the maximum of the current and supplied value. */
    __host__ __device__ T fetch_max(
        T value,
        std::memory_order order = std::memory_order_seq_cst) const noexcept
    {
      static_assert(std::is_integral_v<T>,
                    "system_atomic_ref::fetch_max requires an integral type");
#if defined(__CUDA_ARCH__)
      if constexpr(Local)
      {
        cuda::atomic_ref<T, cuda::thread_scope_system> ref(*value_);
        return ref.fetch_max(value, atomic_detail::to_cuda(order));
      }
      else
      {
        (void)order;
        return atomicMax_system(value_, value);
      }
#else
      const std::memory_order load_order =
          order == std::memory_order_release ||
                  order == std::memory_order_acq_rel
              ? std::memory_order_acquire
              : order;
      T old = load(load_order);
      while(value > old)
      {
        if(compare_exchange_weak(old, value, order,
                                 std::memory_order_relaxed))
          break;
      }
      return old;
#endif
    }

  private:
    T* value_;
  };

  /** Perform a host/device system-scope memory fence. */
  inline __host__ __device__ void system_fence(
      std::memory_order order = std::memory_order_seq_cst) noexcept
  {
#if defined(__CUDA_ARCH__)
    (void)order;
    __threadfence_system();
#else
    std::atomic_thread_fence(order);
#endif
  }
} // namespace cu_managed
