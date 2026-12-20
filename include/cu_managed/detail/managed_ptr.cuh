// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Host/device managed smart pointers. The control block lives in managed
// memory and its reference counts are updated with system-scope atomics so
// that host and device copies can be released concurrently.

#include <cu_managed/atomic.cuh>
#include <cu_managed/host.hpp>
#include <cu_managed/heap_config.hpp>
#include <cu_managed/object.cuh>

#if defined(__CUDACC__)
#include <cu_managed/global_heap.cuh>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#if defined(__CUDACC__)
#define CU_MANAGED_SMART_HD __host__ __device__
#else
#define CU_MANAGED_SMART_HD
#endif

namespace cu_managed
{
  namespace detail
  {
    using count_type = unsigned int;

    CU_MANAGED_SMART_HD inline count_type load_ref(count_type* ptr) noexcept
    {
      system_atomic_ref<count_type> ref(*ptr);
      return ref.load(std::memory_order_acquire);
    }

    CU_MANAGED_SMART_HD inline void retain_ref(count_type* ptr) noexcept
    {
      system_atomic_ref<count_type> ref(*ptr);
      ref.fetch_add(1u, std::memory_order_relaxed);
    }

    CU_MANAGED_SMART_HD inline count_type release_ref(count_type* ptr) noexcept
    {
      system_atomic_ref<count_type> ref(*ptr);
      const count_type old = ref.fetch_sub(1u, std::memory_order_acq_rel);
      if(old == 1u)
        system_fence(std::memory_order_acquire);
      return old;
    }

    CU_MANAGED_SMART_HD inline bool try_retain(count_type* ptr) noexcept
    {
      system_atomic_ref<count_type> ref(*ptr);
      count_type expected = ref.load(std::memory_order_acquire);
      while(expected != 0u)
      {
        if(ref.compare_exchange_strong(expected, expected + 1u,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire))
          return true;
      }
      return false;
    }

    CU_MANAGED_SMART_HD inline void* allocate_block(std::size_t bytes)
    {
#if defined(__CUDA_ARCH__)
      return cu_managed::allocate(bytes);
#else
      return host::allocate(bytes);
#endif
    }

    CU_MANAGED_SMART_HD inline void deallocate_block(void* ptr) noexcept
    {
#if defined(__CUDA_ARCH__)
      cu_managed::deallocate(ptr);
#else
      host::deallocate(ptr);
#endif
    }

    template<class T>
    struct shared_block
    {
      count_type strong = 1;
      count_type weak = 1;
      alignas(T) unsigned char storage[sizeof(T)];

      CU_MANAGED_SMART_HD T* object() noexcept
      {
        return reinterpret_cast<T*>(storage);
      }

      CU_MANAGED_SMART_HD const T* object() const noexcept
      {
        return reinterpret_cast<const T*>(storage);
      }
    };

    template<class T>
    CU_MANAGED_SMART_HD void release_weak(shared_block<T>* block) noexcept
    {
      if(block == nullptr)
        return;
      if(release_ref(&block->weak) == 1u)
        deallocate_block(block);
    }

    template<class T>
    CU_MANAGED_SMART_HD void release_strong(shared_block<T>* block) noexcept
    {
      if(block == nullptr)
        return;
      if(release_ref(&block->strong) == 1u)
      {
        block->object()->~T();
        release_weak(block);
      }
    }
  } // namespace detail

  template<class T>
  class managed_weak_ptr;

  /**
   * Shared ownership of a single managed object.
   *
   * The control block and object live in managed memory, and copies may be
   * retained or released concurrently from host and device code using
   * system-scope reference counting. Concurrent read-only copies are safe;
   * concurrently mutating the same pointer object is not.
   */
  template<class T>
  class managed_shared_ptr
  {
    static_assert(!std::is_array_v<T>,
                  "managed_shared_ptr<T> is for scalar types; use the T[] specialization");

  public:
    using element_type = T;

    managed_shared_ptr() noexcept = default;

    CU_MANAGED_SMART_HD managed_shared_ptr(const managed_shared_ptr& other) noexcept
        : block_(other.block_)
    {
      if(block_)
        detail::retain_ref(&block_->strong);
    }

    CU_MANAGED_SMART_HD managed_shared_ptr(managed_shared_ptr&& other) noexcept
        : block_(other.block_)
    {
      other.block_ = nullptr;
    }

    CU_MANAGED_SMART_HD ~managed_shared_ptr()
    {
      detail::release_strong(block_);
    }

    CU_MANAGED_SMART_HD managed_shared_ptr& operator=(const managed_shared_ptr& other) noexcept
    {
      if(this != &other)
      {
        detail::shared_block<T>* old = block_;
        block_ = other.block_;
        if(block_)
          detail::retain_ref(&block_->strong);
        detail::release_strong(old);
      }
      return *this;
    }

    CU_MANAGED_SMART_HD managed_shared_ptr& operator=(managed_shared_ptr&& other) noexcept
    {
      if(this != &other)
      {
        detail::release_strong(block_);
        block_ = other.block_;
        other.block_ = nullptr;
      }
      return *this;
    }

    CU_MANAGED_SMART_HD T* get() const noexcept
    {
      return block_ ? block_->object() : nullptr;
    }

    CU_MANAGED_SMART_HD T& operator*() const
    {
      return *get();
    }

    CU_MANAGED_SMART_HD T* operator->() const noexcept
    {
      return get();
    }

    CU_MANAGED_SMART_HD explicit operator bool() const noexcept
    {
      return block_ != nullptr;
    }

    CU_MANAGED_SMART_HD std::uint32_t use_count() const noexcept
    {
      return block_ ? detail::load_ref(&block_->strong) : 0u;
    }

    CU_MANAGED_SMART_HD void reset() noexcept
    {
      detail::shared_block<T>* old = block_;
      block_ = nullptr;
      detail::release_strong(old);
    }

    managed_weak_ptr<T> weak() const;

    CU_MANAGED_SMART_HD void swap(managed_shared_ptr& other) noexcept
    {
      auto* temporary = block_;
      block_ = other.block_;
      other.block_ = temporary;
    }

  private:
    struct adopt_tag
    {
    };

    CU_MANAGED_SMART_HD explicit managed_shared_ptr(detail::shared_block<T>* block,
                                adopt_tag) noexcept
        : block_(block)
    {
    }

    template<class U, class... Args>
    /** @cond */
    friend CU_MANAGED_SMART_HD managed_shared_ptr<U>
    make_managed_shared(Args&&... args) requires (!std::is_array_v<U>);
    /** @endcond */
    /** @cond */
    friend class managed_weak_ptr<T>;
    /** @endcond */

    detail::shared_block<T>* block_ = nullptr;
  };

  /**
   * Weak observation of an object owned by managed_shared_ptr.
   *
   * lock() returns a shared owner when the strong count is still nonzero.
   * A weak_ptr does not keep the object alive.
   */
  template<class T>
  class managed_weak_ptr
  {
    static_assert(!std::is_array_v<T>,
                  "managed_weak_ptr<T> is for scalar types; use the T[] specialization");

  public:
    managed_weak_ptr() noexcept = default;

    CU_MANAGED_SMART_HD managed_weak_ptr(const managed_shared_ptr<T>& shared) noexcept
        : block_(shared.block_)
    {
      if(block_)
        detail::retain_ref(&block_->weak);
    }

    CU_MANAGED_SMART_HD managed_weak_ptr(const managed_weak_ptr& other) noexcept
        : block_(other.block_)
    {
      if(block_)
        detail::retain_ref(&block_->weak);
    }

    CU_MANAGED_SMART_HD managed_weak_ptr(managed_weak_ptr&& other) noexcept
        : block_(other.block_)
    {
      other.block_ = nullptr;
    }

    CU_MANAGED_SMART_HD ~managed_weak_ptr()
    {
      detail::release_weak(block_);
    }

    CU_MANAGED_SMART_HD managed_weak_ptr& operator=(const managed_weak_ptr& other) noexcept
    {
      if(this != &other)
      {
        detail::shared_block<T>* old = block_;
        block_ = other.block_;
        if(block_)
          detail::retain_ref(&block_->weak);
        detail::release_weak(old);
      }
      return *this;
    }

    CU_MANAGED_SMART_HD managed_weak_ptr& operator=(managed_weak_ptr&& other) noexcept
    {
      if(this != &other)
      {
        detail::release_weak(block_);
        block_ = other.block_;
        other.block_ = nullptr;
      }
      return *this;
    }

    CU_MANAGED_SMART_HD std::uint32_t use_count() const noexcept
    {
      return block_ ? detail::load_ref(&block_->strong) : 0u;
    }

    CU_MANAGED_SMART_HD bool expired() const noexcept
    {
      return use_count() == 0u;
    }

    CU_MANAGED_SMART_HD managed_shared_ptr<T> lock() const noexcept
    {
      if(block_ == nullptr)
        return {};

      // Keep the control block alive while trying to promote the weak
      // reference to a strong one.
      detail::retain_ref(&block_->weak);
      if(detail::try_retain(&block_->strong))
      {
        detail::release_weak(block_);
        return managed_shared_ptr<T>(block_,
                                     typename managed_shared_ptr<T>::adopt_tag{});
      }
      detail::release_weak(block_);
      return {};
    }

    CU_MANAGED_SMART_HD void reset() noexcept
    {
      detail::shared_block<T>* old = block_;
      block_ = nullptr;
      detail::release_weak(old);
    }

    CU_MANAGED_SMART_HD void swap(managed_weak_ptr& other) noexcept
    {
      auto* temporary = block_;
      block_ = other.block_;
      other.block_ = temporary;
    }

  private:
    /** @cond */
    friend class managed_shared_ptr<T>;
    /** @endcond */

    detail::shared_block<T>* block_ = nullptr;
  };

  template<class T>
  managed_weak_ptr<T> managed_shared_ptr<T>::weak() const
  {
    return managed_weak_ptr<T>(*this);
  }

  /** Construct a shared managed object with a control block in managed memory. */
  template<class T, class... Args>
  CU_MANAGED_SMART_HD managed_shared_ptr<T> make_managed_shared(Args&&... args)
      requires (!std::is_array_v<T>)
  {
    using block_type = detail::shared_block<T>;
    static_assert(alignof(block_type) <= heap_config::dataAlignment,
                  "managed_shared_ptr: T alignment exceeds heap alignment");

#if defined(__CUDA_ARCH__)
    block_type* block =
        static_cast<block_type*>(detail::allocate_block(sizeof(block_type)));
    block->strong = 1u;
    block->weak = 1u;
    ::new (static_cast<void*>(block->storage)) T(std::forward<Args>(args)...);
    return managed_shared_ptr<T>(
        block, typename managed_shared_ptr<T>::adopt_tag{});
#else
    void* memory = detail::allocate_block(sizeof(block_type));
    block_type* block = static_cast<block_type*>(memory);
    block->strong = 1u;
    block->weak = 1u;
    try
    {
      ::new (static_cast<void*>(block->storage)) T(std::forward<Args>(args)...);
    }
    catch(...)
    {
      detail::deallocate_block(block);
      throw;
    }
    return managed_shared_ptr<T>(
        block, typename managed_shared_ptr<T>::adopt_tag{});
#endif
  }

  // Intrusive strong-reference pointer. The managed type derives from
  // managed_ref_counted<T> and is allocated with new/delete (Object provides
  // the managed allocation path).
  /**
   * Intrusive reference-counting base for managed objects.
   *
   * Derive from this type to use managed_intrusive_ptr. The count is updated
   * with system-scope atomics so host and device copies can release
   * concurrently. The object must be destroyed through the intrusive pointer
   * or ref_counted release path, not by an unrelated owner.
   */
  template<class Derived>
  class managed_ref_counted : public Object
  {
  public:
    managed_ref_counted() noexcept = default;

    managed_ref_counted(const managed_ref_counted&) = delete;
    managed_ref_counted& operator=(const managed_ref_counted&) = delete;

    CU_MANAGED_SMART_HD void retain() noexcept
    {
      detail::retain_ref(&refs_);
    }

    CU_MANAGED_SMART_HD void release() noexcept
    {
      if(detail::release_ref(&refs_) == 1u)
        delete static_cast<Derived*>(this);
    }

    CU_MANAGED_SMART_HD std::uint32_t use_count() const noexcept
    {
      return detail::load_ref(const_cast<detail::count_type*>(
          &refs_));
    }

  protected:
    CU_MANAGED_SMART_HD ~managed_ref_counted() {}

  private:
    detail::count_type refs_ = 1u;
  };

  /**
   * Intrusive shared ownership for types derived from managed_ref_counted.
   *
   * Copies adjust the object's embedded reference count with system-scope
   * atomics. Use make_managed_intrusive() to construct a new object.
   */
  template<class T>
  class managed_intrusive_ptr
  {
  public:
    managed_intrusive_ptr() noexcept = default;

    CU_MANAGED_SMART_HD managed_intrusive_ptr(const managed_intrusive_ptr& other) noexcept
        : ptr_(other.ptr_)
    {
      if(ptr_)
        ptr_->retain();
    }

    CU_MANAGED_SMART_HD managed_intrusive_ptr(managed_intrusive_ptr&& other) noexcept
        : ptr_(other.ptr_)
    {
      other.ptr_ = nullptr;
    }

    CU_MANAGED_SMART_HD ~managed_intrusive_ptr()
    {
      if(ptr_)
        ptr_->release();
    }

    CU_MANAGED_SMART_HD managed_intrusive_ptr& operator=(const managed_intrusive_ptr& other) noexcept
    {
      if(this != &other)
      {
        T* old = ptr_;
        ptr_ = other.ptr_;
        if(ptr_)
          ptr_->retain();
        if(old)
          old->release();
      }
      return *this;
    }

    CU_MANAGED_SMART_HD managed_intrusive_ptr& operator=(managed_intrusive_ptr&& other) noexcept
    {
      if(this != &other)
      {
        if(ptr_)
          ptr_->release();
        ptr_ = other.ptr_;
        other.ptr_ = nullptr;
      }
      return *this;
    }

    CU_MANAGED_SMART_HD T* get() const noexcept { return ptr_; }
    CU_MANAGED_SMART_HD T& operator*() const { return *ptr_; }
    CU_MANAGED_SMART_HD T* operator->() const noexcept { return ptr_; }
    CU_MANAGED_SMART_HD explicit operator bool() const noexcept
    {
      return ptr_ != nullptr;
    }
    CU_MANAGED_SMART_HD std::uint32_t use_count() const noexcept
    {
      return ptr_ ? ptr_->use_count() : 0u;
    }

    CU_MANAGED_SMART_HD void reset() noexcept
    {
      T* old = ptr_;
      ptr_ = nullptr;
      if(old)
        old->release();
    }

    CU_MANAGED_SMART_HD void swap(managed_intrusive_ptr& other) noexcept
    {
      T* temporary = ptr_;
      ptr_ = other.ptr_;
      other.ptr_ = temporary;
    }

  private:
    struct adopt_tag
    {
    };

    CU_MANAGED_SMART_HD explicit managed_intrusive_ptr(T* ptr, adopt_tag) noexcept : ptr_(ptr) {}

    template<class U, class... Args>
    /** @cond */
    friend CU_MANAGED_SMART_HD managed_intrusive_ptr<U>
    make_managed_intrusive(Args&&... args);
    /** @endcond */

    T* ptr_ = nullptr;
  };

  /** Construct a managed_ref_counted object and return an intrusive pointer. */
  template<class T, class... Args>
  CU_MANAGED_SMART_HD managed_intrusive_ptr<T> make_managed_intrusive(
      Args&&... args)
  {
    T* object = new T(std::forward<Args>(args)...);
    return managed_intrusive_ptr<T>(
        object, typename managed_intrusive_ptr<T>::adopt_tag{});
  }

#if defined(__CUDACC__)
  namespace detail
  {
    template<class T>
    struct device_shared_block
    {
      unsigned int strong = 1u;
      unsigned int weak = 1u;
      alignas(T) unsigned char storage[sizeof(T)];

      __device__ T* object() noexcept
      {
        return reinterpret_cast<T*>(storage);
      }
    };
  }

  template<class T>
  class device_weak_ptr;

  // Device-only shared ownership. The control block and object are allocated
  // from the managed heap, but all access and reference counting are device
  // scope; the host must not access the control block. Use managed_shared_ptr
  // when ownership spans host and device.
  /**
   * Device-only shared ownership using device-scope reference counting.
   *
   * The control block and object must not be accessed from host code. Use
   * managed_shared_ptr when ownership or reference counting must cross the
   * host/device boundary.
   */
  template<class T>
  class device_shared_ptr
  {
  public:
    __device__ device_shared_ptr() noexcept {}

    __device__ device_shared_ptr(const device_shared_ptr& other) noexcept
        : block_(other.block_)
    {
      if(block_)
        atomicAdd(&block_->strong, 1u);
    }

    __device__ device_shared_ptr(device_shared_ptr&& other) noexcept
        : block_(other.block_)
    {
      other.block_ = nullptr;
    }

    __device__ ~device_shared_ptr()
    {
      release();
    }

    __device__ device_shared_ptr& operator=(const device_shared_ptr& other) noexcept
    {
      if(this != &other)
      {
        detail::device_shared_block<T>* old = block_;
        block_ = other.block_;
        if(block_)
          atomicAdd(&block_->strong, 1u);
        release_block(old);
      }
      return *this;
    }

    __device__ device_shared_ptr& operator=(device_shared_ptr&& other) noexcept
    {
      if(this != &other)
      {
        release();
        block_ = other.block_;
        other.block_ = nullptr;
      }
      return *this;
    }

    __device__ T* get() const noexcept
    {
      return block_ ? block_->object() : nullptr;
    }

    __device__ T& operator*() const { return *get(); }
    __device__ T* operator->() const noexcept { return get(); }
    __device__ explicit operator bool() const noexcept
    {
      return block_ != nullptr;
    }

    __device__ unsigned int use_count() const noexcept
    {
      return block_ ? atomicAdd(&block_->strong, 0u) : 0u;
    }

    __device__ void reset() noexcept
    {
      release();
    }

    __device__ void swap(device_shared_ptr& other) noexcept
    {
      auto* temporary = block_;
      block_ = other.block_;
      other.block_ = temporary;
    }

    __device__ device_weak_ptr<T> weak() const;

  private:
    struct adopt_tag
    {
    };

    __device__ explicit device_shared_ptr(
        detail::device_shared_block<T>* block, adopt_tag) noexcept
        : block_(block)
    {
    }

    template<class U, class... Args>
    /** @cond */
    friend __device__ device_shared_ptr<U> make_device_shared(Args&&... args);
    /** @endcond */
    /** @cond */
    friend class device_weak_ptr<T>;
    /** @endcond */

    __device__ void release() noexcept
    {
      auto* old = block_;
      block_ = nullptr;
      release_block(old);
    }

    __device__ static void release_weak(
        detail::device_shared_block<T>* block) noexcept
    {
      if(block == nullptr)
        return;
      if(atomicSub(&block->weak, 1u) == 1u)
      {
        __threadfence();
        cu_managed::deallocate(block);
      }
    }

    __device__ static void release_block(
        detail::device_shared_block<T>* block) noexcept
    {
      if(block == nullptr)
        return;
      if(atomicSub(&block->strong, 1u) == 1u)
      {
        __threadfence();
        block->object()->~T();
        release_weak(block);
      }
    }

    detail::device_shared_block<T>* block_ = nullptr;
  };

  // Device-only weak reference to a device_shared_ptr. It keeps the control
  // block alive without keeping the payload alive.
  /** Device-only weak observation of a device_shared_ptr. */
  template<class T>
  class device_weak_ptr
  {
  public:
    __device__ device_weak_ptr() noexcept {}

    __device__ device_weak_ptr(const device_shared_ptr<T>& shared) noexcept
        : block_(shared.block_)
    {
      if(block_)
        atomicAdd(&block_->weak, 1u);
    }

    __device__ device_weak_ptr(const device_weak_ptr& other) noexcept
        : block_(other.block_)
    {
      if(block_)
        atomicAdd(&block_->weak, 1u);
    }

    __device__ device_weak_ptr(device_weak_ptr&& other) noexcept
        : block_(other.block_)
    {
      other.block_ = nullptr;
    }

    __device__ ~device_weak_ptr()
    {
      reset();
    }

    __device__ device_weak_ptr& operator=(
        const device_weak_ptr& other) noexcept
    {
      if(this != &other)
      {
        auto* old = block_;
        block_ = other.block_;
        if(block_)
          atomicAdd(&block_->weak, 1u);
        device_shared_ptr<T>::release_weak(old);
      }
      return *this;
    }

    __device__ device_weak_ptr& operator=(device_weak_ptr&& other) noexcept
    {
      if(this != &other)
      {
        reset();
        block_ = other.block_;
        other.block_ = nullptr;
      }
      return *this;
    }

    __device__ unsigned int use_count() const noexcept
    {
      return block_ ? atomicAdd(&block_->strong, 0u) : 0u;
    }

    __device__ bool expired() const noexcept
    {
      return use_count() == 0u;
    }

    __device__ device_shared_ptr<T> lock() const noexcept
    {
      if(block_ == nullptr)
        return {};

      // Keep the control block alive while promoting the weak reference.
      atomicAdd(&block_->weak, 1u);
      unsigned int old = atomicAdd(&block_->strong, 0u);
      bool promoted = false;
      while(old != 0u)
      {
        const unsigned int previous =
            atomicCAS(&block_->strong, old, old + 1u);
        if(previous == old)
        {
          promoted = true;
          break;
        }
        old = previous;
      }

      if(!promoted)
      {
        device_shared_ptr<T>::release_weak(block_);
        return {};
      }

      device_shared_ptr<T>::release_weak(block_);
      return device_shared_ptr<T>(
          block_, typename device_shared_ptr<T>::adopt_tag{});
    }

    __device__ void reset() noexcept
    {
      auto* old = block_;
      block_ = nullptr;
      device_shared_ptr<T>::release_weak(old);
    }

    __device__ void swap(device_weak_ptr& other) noexcept
    {
      auto* temporary = block_;
      block_ = other.block_;
      other.block_ = temporary;
    }

  private:
    detail::device_shared_block<T>* block_ = nullptr;
  };

  template<class T>
  __device__ device_weak_ptr<T> device_shared_ptr<T>::weak() const
  {
    return device_weak_ptr<T>(*this);
  }

  /** Construct a device-only shared object and its device-scope control block. */
  template<class T, class... Args>
  __device__ device_shared_ptr<T> make_device_shared(Args&&... args)
  {
    using block_type = detail::device_shared_block<T>;
    static_assert(alignof(block_type) <= heap_config::dataAlignment,
                  "device_shared_ptr: T alignment exceeds heap alignment");

    block_type* block = static_cast<block_type*>(
        cu_managed::allocate(sizeof(block_type)));
    block->strong = 1u;
    block->weak = 1u;
    ::new (static_cast<void*>(block->storage)) T(std::forward<Args>(args)...);
    return device_shared_ptr<T>(
        block, typename device_shared_ptr<T>::adopt_tag{});
  }
#endif

#if defined(__CUDACC__)
  // Device-local unique ownership. This type intentionally has no cross-domain
  // adoption/release bridge; use managed_shared_ptr when ownership must span
  // host and device.
  /**
   * Device-local unique ownership.
   *
   * The object is created, used, and destroyed on the device. There is
   * intentionally no host/device ownership handoff for this pointer type.
   */
  template<class T>
  class device_unique_ptr
  {
  public:
    __device__ device_unique_ptr() noexcept {}
    device_unique_ptr(const device_unique_ptr&) = delete;
    device_unique_ptr& operator=(const device_unique_ptr&) = delete;

    __device__ device_unique_ptr(device_unique_ptr&& other) noexcept
        : ptr_(other.ptr_)
    {
      other.ptr_ = nullptr;
    }

    __device__ ~device_unique_ptr()
    {
      reset();
    }

    __device__ device_unique_ptr& operator=(device_unique_ptr&& other) noexcept
    {
      if(this != &other)
      {
        reset();
        ptr_ = other.ptr_;
        other.ptr_ = nullptr;
      }
      return *this;
    }

    __device__ T* get() const noexcept { return ptr_; }
    __device__ T& operator*() const { return *ptr_; }
    __device__ T* operator->() const noexcept { return ptr_; }
    __device__ explicit operator bool() const noexcept
    {
      return ptr_ != nullptr;
    }

    __device__ void reset() noexcept
    {
      if(ptr_ != nullptr)
      {
        ptr_->~T();
        cu_managed::deallocate(ptr_);
        ptr_ = nullptr;
      }
    }

    __device__ void swap(device_unique_ptr& other) noexcept
    {
      T* temporary = ptr_;
      ptr_ = other.ptr_;
      other.ptr_ = temporary;
    }

  private:
    struct adopt_tag
    {
    };

    __device__ explicit device_unique_ptr(T* ptr, adopt_tag) noexcept
        : ptr_(ptr)
    {
    }

    template<class U, class... Args>
    /** @cond */
    friend __device__ device_unique_ptr<U> make_device_unique(Args&&... args);
    /** @endcond */

    T* ptr_ = nullptr;
  };

  /** Construct a device-local object and return its unique owner. */
  template<class T, class... Args>
  __device__ device_unique_ptr<T> make_device_unique(Args&&... args)
  {
    static_assert(alignof(T) <= heap_config::dataAlignment,
                  "managed device_unique_ptr: T alignment exceeds heap alignment");

    void* memory = cu_managed::allocate(sizeof(T));
    T* object = ::new (memory) T(std::forward<Args>(args)...);
    return device_unique_ptr<T>(
        object, typename device_unique_ptr<T>::adopt_tag{});
  }
#endif

#if defined(__CUDACC__)
  // Device-only intrusive reference counting. The count lives in the managed
  // object and uses device-scope atomics; the host must not access it.
  /**
   * Device-scope intrusive reference-counting base.
   *
   * Derive from this type to use device_intrusive_ptr. The embedded count is
   * device-scope and must not be accessed by the host.
   */
  template<class Derived>
  class device_ref_counted : public Object
  {
  public:
    __device__ device_ref_counted() noexcept {}
    device_ref_counted(const device_ref_counted&) = delete;
    device_ref_counted& operator=(const device_ref_counted&) = delete;

    __device__ void retain() noexcept
    {
      atomicAdd(&refs_, 1u);
    }

    __device__ void release() noexcept
    {
      if(atomicSub(&refs_, 1u) == 1u)
      {
        __threadfence();
        delete static_cast<Derived*>(this);
      }
    }

    __device__ unsigned int use_count() const noexcept
    {
      return atomicAdd(const_cast<unsigned int*>(&refs_), 0u);
    }

  protected:
    __device__ ~device_ref_counted() {}

  private:
    unsigned int refs_ = 1u;
  };

  /** Device-only intrusive shared ownership for device_ref_counted objects. */
  template<class T>
  class device_intrusive_ptr
  {
  public:
    __device__ device_intrusive_ptr() noexcept {}

    __device__ device_intrusive_ptr(
        const device_intrusive_ptr& other) noexcept
        : ptr_(other.ptr_)
    {
      if(ptr_)
        ptr_->retain();
    }

    __device__ device_intrusive_ptr(device_intrusive_ptr&& other) noexcept
        : ptr_(other.ptr_)
    {
      other.ptr_ = nullptr;
    }

    __device__ ~device_intrusive_ptr()
    {
      if(ptr_)
        ptr_->release();
    }

    __device__ device_intrusive_ptr& operator=(
        const device_intrusive_ptr& other) noexcept
    {
      if(this != &other)
      {
        T* old = ptr_;
        ptr_ = other.ptr_;
        if(ptr_)
          ptr_->retain();
        if(old)
          old->release();
      }
      return *this;
    }

    __device__ device_intrusive_ptr& operator=(
        device_intrusive_ptr&& other) noexcept
    {
      if(this != &other)
      {
        if(ptr_)
          ptr_->release();
        ptr_ = other.ptr_;
        other.ptr_ = nullptr;
      }
      return *this;
    }

    __device__ T* get() const noexcept { return ptr_; }
    __device__ T& operator*() const { return *ptr_; }
    __device__ T* operator->() const noexcept { return ptr_; }
    __device__ explicit operator bool() const noexcept
    {
      return ptr_ != nullptr;
    }

    __device__ unsigned int use_count() const noexcept
    {
      return ptr_ ? ptr_->use_count() : 0u;
    }

    __device__ void reset() noexcept
    {
      T* old = ptr_;
      ptr_ = nullptr;
      if(old)
        old->release();
    }

    __device__ void swap(device_intrusive_ptr& other) noexcept
    {
      T* temporary = ptr_;
      ptr_ = other.ptr_;
      other.ptr_ = temporary;
    }

  private:
    struct adopt_tag
    {
    };

    __device__ explicit device_intrusive_ptr(T* ptr, adopt_tag) noexcept
        : ptr_(ptr)
    {
    }

    template<class U, class... Args>
    /** @cond */
    friend __device__ device_intrusive_ptr<U>
    make_device_intrusive(Args&&... args);
    /** @endcond */

    T* ptr_ = nullptr;
  };

  template<class T, class... Args>
  __device__ device_intrusive_ptr<T> make_device_intrusive(Args&&... args)
  {
    T* object = new T(std::forward<Args>(args)...);
    return device_intrusive_ptr<T>(
        object, typename device_intrusive_ptr<T>::adopt_tag{});
  }
#endif

} // namespace cu_managed
