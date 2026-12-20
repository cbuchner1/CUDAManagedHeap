// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Runtime-sized shared array ownership. This is the array form of
// managed_shared_ptr; elements are default-constructed and destroyed as a
// group. Use managed_raw_array for uninitialized container storage.

#include <cu_managed/detail/managed_ptr.cuh>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cu_managed
{
  namespace detail
  {
    template<class T>
    struct managed_array_block
    {
      count_type strong = 1u;
      count_type weak = 1u;
      T* data = nullptr;
      std::size_t size = 0;
    };

    template<class T>
    CU_MANAGED_SMART_HD T* allocate_managed_array(std::size_t count)
    {
#if defined(__CUDA_ARCH__)
      return cu_managed::allocate_array<T>(count);
#else
      return cu_managed::host::allocate_array<T>(count);
#endif
    }

    template<class T>
    CU_MANAGED_SMART_HD void deallocate_managed_array(T* pointer) noexcept
    {
#if defined(__CUDA_ARCH__)
      cu_managed::deallocate_array<T>(pointer);
#else
      cu_managed::host::deallocate_array<T>(pointer);
#endif
    }

    template<class T>
    CU_MANAGED_SMART_HD void release_array_weak(
        managed_array_block<T>* block) noexcept
    {
      if(block == nullptr)
        return;
      if(release_ref(&block->weak) == 1u)
        deallocate_block(block);
    }

    template<class T>
    CU_MANAGED_SMART_HD void release_array_strong(
        managed_array_block<T>* block) noexcept
    {
      if(block == nullptr)
        return;
      if(release_ref(&block->strong) == 1u)
      {
        deallocate_managed_array<T>(block->data);
        release_array_weak(block);
      }
    }
  } // namespace detail

  template<class T>
  class managed_weak_ptr<T[]>;

  /**
   * Shared ownership of a runtime-sized managed array.
   *
   * Elements are default-constructed when the array is created and destroyed
   * as a group when the last strong owner is released. The control block uses
   * system-scope reference counting and may be copied between host and device.
   */
  template<class T>
  class managed_shared_ptr<T[]>
  {
  public:
    using element_type = T;

    managed_shared_ptr() noexcept = default;

    CU_MANAGED_SMART_HD managed_shared_ptr(
        const managed_shared_ptr& other) noexcept
        : block_(other.block_)
    {
      if(block_)
        detail::retain_ref(&block_->strong);
    }

    CU_MANAGED_SMART_HD managed_shared_ptr(
        managed_shared_ptr&& other) noexcept
        : block_(other.block_)
    {
      other.block_ = nullptr;
    }

    CU_MANAGED_SMART_HD ~managed_shared_ptr()
    {
      detail::release_array_strong(block_);
    }

    CU_MANAGED_SMART_HD managed_shared_ptr& operator=(
        const managed_shared_ptr& other) noexcept
    {
      if(this != &other)
      {
        detail::managed_array_block<T>* old = block_;
        block_ = other.block_;
        if(block_)
          detail::retain_ref(&block_->strong);
        detail::release_array_strong(old);
      }
      return *this;
    }

    CU_MANAGED_SMART_HD managed_shared_ptr& operator=(
        managed_shared_ptr&& other) noexcept
    {
      if(this != &other)
      {
        detail::release_array_strong(block_);
        block_ = other.block_;
        other.block_ = nullptr;
      }
      return *this;
    }

    CU_MANAGED_SMART_HD T* get() const noexcept
    {
      return block_ ? block_->data : nullptr;
    }

    CU_MANAGED_SMART_HD T* data() const noexcept { return get(); }

    CU_MANAGED_SMART_HD T& operator[](std::size_t index) const
    {
      return block_->data[index];
    }

    CU_MANAGED_SMART_HD std::size_t size() const noexcept
    {
      return block_ ? block_->size : 0;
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
      detail::managed_array_block<T>* old = block_;
      block_ = nullptr;
      detail::release_array_strong(old);
    }

    CU_MANAGED_SMART_HD void swap(managed_shared_ptr& other) noexcept
    {
      auto* temporary = block_;
      block_ = other.block_;
      other.block_ = temporary;
    }

    CU_MANAGED_SMART_HD managed_weak_ptr<T[]> weak() const;

  private:
    struct adopt_tag
    {
    };

    CU_MANAGED_SMART_HD explicit managed_shared_ptr(
        detail::managed_array_block<T>* block, adopt_tag) noexcept
        : block_(block)
    {
    }

    template<class U>
    /** @cond */
    friend CU_MANAGED_SMART_HD managed_shared_ptr<U> make_managed_shared(
        std::size_t count) requires std::is_unbounded_array_v<U>;
    /** @endcond */
    /** @cond */
    friend class managed_weak_ptr<T[]>;
    /** @endcond */

    detail::managed_array_block<T>* block_ = nullptr;
  };

  /** Weak observation of a managed_shared_ptr<T[]> array. */
  template<class T>
  class managed_weak_ptr<T[]>
  {
  public:
    managed_weak_ptr() noexcept = default;

    CU_MANAGED_SMART_HD managed_weak_ptr(
        const managed_shared_ptr<T[]>& shared) noexcept
        : block_(shared.block_)
    {
      if(block_)
        detail::retain_ref(&block_->weak);
    }

    CU_MANAGED_SMART_HD managed_weak_ptr(
        const managed_weak_ptr& other) noexcept
        : block_(other.block_)
    {
      if(block_)
        detail::retain_ref(&block_->weak);
    }

    CU_MANAGED_SMART_HD managed_weak_ptr(
        managed_weak_ptr&& other) noexcept
        : block_(other.block_)
    {
      other.block_ = nullptr;
    }

    CU_MANAGED_SMART_HD ~managed_weak_ptr()
    {
      detail::release_array_weak(block_);
    }

    CU_MANAGED_SMART_HD managed_weak_ptr& operator=(
        const managed_weak_ptr& other) noexcept
    {
      if(this != &other)
      {
        detail::managed_array_block<T>* old = block_;
        block_ = other.block_;
        if(block_)
          detail::retain_ref(&block_->weak);
        detail::release_array_weak(old);
      }
      return *this;
    }

    CU_MANAGED_SMART_HD managed_weak_ptr& operator=(
        managed_weak_ptr&& other) noexcept
    {
      if(this != &other)
      {
        detail::release_array_weak(block_);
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

    CU_MANAGED_SMART_HD managed_shared_ptr<T[]> lock() const noexcept
    {
      if(block_ == nullptr)
        return {};

      detail::retain_ref(&block_->weak);
      if(detail::try_retain(&block_->strong))
      {
        detail::release_array_weak(block_);
        return managed_shared_ptr<T[]>(
            block_, typename managed_shared_ptr<T[]>::adopt_tag{});
      }
      detail::release_array_weak(block_);
      return {};
    }

    CU_MANAGED_SMART_HD void reset() noexcept
    {
      detail::managed_array_block<T>* old = block_;
      block_ = nullptr;
      detail::release_array_weak(old);
    }

    CU_MANAGED_SMART_HD void swap(managed_weak_ptr& other) noexcept
    {
      auto* temporary = block_;
      block_ = other.block_;
      other.block_ = temporary;
    }

  private:
    /** @cond */
    friend class managed_shared_ptr<T[]>;
    /** @endcond */

    detail::managed_array_block<T>* block_ = nullptr;
  };

  template<class T>
  CU_MANAGED_SMART_HD managed_weak_ptr<T[]>
  managed_shared_ptr<T[]>::weak() const
  {
    return managed_weak_ptr<T[]>(*this);
  }

  /** Construct a runtime-sized shared managed array of count elements. */
  template<class T>
  CU_MANAGED_SMART_HD managed_shared_ptr<T> make_managed_shared(
      std::size_t count) requires std::is_unbounded_array_v<T>
  {
    using element_type = std::remove_extent_t<T>;
    static_assert(alignof(element_type) <= heap_config::dataAlignment,
                  "managed_shared_ptr<T[]>: T alignment exceeds heap alignment");

    using block_type = detail::managed_array_block<element_type>;
#if defined(__CUDA_ARCH__)
    block_type* block = static_cast<block_type*>(
        detail::allocate_block(sizeof(block_type)));
    block->strong = 1u;
    block->weak = 1u;
    block->size = count;
    block->data = detail::allocate_managed_array<element_type>(count);
    return managed_shared_ptr<T>(
        block, typename managed_shared_ptr<T>::adopt_tag{});
#else
    void* memory = detail::allocate_block(sizeof(block_type));
    block_type* block = static_cast<block_type*>(memory);
    block->strong = 1u;
    block->weak = 1u;
    block->size = count;
    try
    {
      block->data = detail::allocate_managed_array<element_type>(count);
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
} // namespace cu_managed
