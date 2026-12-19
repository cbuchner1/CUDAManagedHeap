#pragma once

// Host/device mutual exclusion for state stored in managed memory. The lock
// word must be reachable from both the host and device threads that contend on
// it, normally because it is embedded in a managed object.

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
#include <cstdint>
#ifndef __CUDA_ARCH__
#include <thread>
#endif

namespace cu_managed
{
  class system_mutex
  {
  public:
    __host__ __device__ system_mutex() noexcept {}
    system_mutex(const system_mutex&) = delete;
    system_mutex& operator=(const system_mutex&) = delete;

    __host__ __device__ void lock() noexcept
    {
#if defined(__CUDA_ARCH__)
      cuda::atomic_ref<unsigned int, cuda::thread_scope_system> word(state_);
      for(;;)
      {
        if(word.exchange(1u, cuda::memory_order_acquire) == 0u)
          return;
        while(word.load(cuda::memory_order_relaxed) != 0u)
          backoff();
      }
#else
      std::atomic_ref<unsigned int> word(state_);
      for(;;)
      {
        if(word.exchange(1u, std::memory_order_acquire) == 0u)
          return;
        while(word.load(std::memory_order_relaxed) != 0u)
          backoff();
      }
#endif
    }

    __host__ __device__ bool try_lock() noexcept
    {
#if defined(__CUDA_ARCH__)
      cuda::atomic_ref<unsigned int, cuda::thread_scope_system> word(state_);
      return word.exchange(1u, cuda::memory_order_acquire) == 0u;
#else
      std::atomic_ref<unsigned int> word(state_);
      return word.exchange(1u, std::memory_order_acquire) == 0u;
#endif
    }

    __host__ __device__ void unlock() noexcept
    {
#if defined(__CUDA_ARCH__)
      cuda::atomic_ref<unsigned int, cuda::thread_scope_system> word(state_);
      word.store(0u, cuda::memory_order_release);
#else
      std::atomic_ref<unsigned int> word(state_);
      word.store(0u, std::memory_order_release);
#endif
    }

  private:
    __host__ __device__ static void backoff() noexcept
    {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
      __nanosleep(64);
#endif
#else
      std::this_thread::yield();
#endif
    }

    unsigned int state_ = 0;
  };

  class dual_system_lock
  {
  public:
    __host__ __device__ explicit dual_system_lock(
        system_mutex& lhs, system_mutex& rhs) noexcept
        : first_(nullptr), second_(nullptr)
    {
      if(&lhs == &rhs)
      {
        lhs.lock();
        first_ = &lhs;
        return;
      }

      if(reinterpret_cast<std::uintptr_t>(&lhs) <
         reinterpret_cast<std::uintptr_t>(&rhs))
      {
        first_ = &lhs;
        second_ = &rhs;
      }
      else
      {
        first_ = &rhs;
        second_ = &lhs;
      }
      first_->lock();
      second_->lock();
    }

    dual_system_lock(const dual_system_lock&) = delete;
    dual_system_lock& operator=(const dual_system_lock&) = delete;

    __host__ __device__ ~dual_system_lock()
    {
      if(second_ != nullptr)
        second_->unlock();
      if(first_ != nullptr)
        first_->unlock();
    }

  private:
    system_mutex* first_;
    system_mutex* second_;
  };

  class system_lock_guard
  {
  public:
    __host__ __device__ explicit system_lock_guard(system_mutex& mutex) noexcept
        : mutex_(&mutex)
    {
      mutex_->lock();
    }

    system_lock_guard(const system_lock_guard&) = delete;
    system_lock_guard& operator=(const system_lock_guard&) = delete;

    __host__ __device__ ~system_lock_guard()
    {
      mutex_->unlock();
    }

  private:
    system_mutex* mutex_;
  };
} // namespace cu_managed
