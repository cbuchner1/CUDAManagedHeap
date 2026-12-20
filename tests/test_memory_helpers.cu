// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

int cu_managed_memory_link_probe();

namespace
{
  struct RelocateValue
  {
    __host__ __device__ explicit RelocateValue(int initial) : value(initial) {}
    __host__ __device__ RelocateValue(const RelocateValue& other)
        : value(other.value)
    {
    }
    __host__ __device__ RelocateValue(RelocateValue&& other) noexcept
        : value(other.value)
    {
      other.value = -1;
    }
    __host__ __device__ ~RelocateValue() {}

    int value;
  };

  struct ThrowingMoveValue
  {
    __host__ __device__ explicit ThrowingMoveValue(int initial) : value(initial) {}
    __host__ __device__ ThrowingMoveValue(const ThrowingMoveValue& other)
        : value(other.value)
    {
    }
    __host__ __device__ ThrowingMoveValue(ThrowingMoveValue&& other) noexcept(false)
        : value(other.value)
    {
      other.value = -1;
    }
    __host__ __device__ ~ThrowingMoveValue() {}

    int value;
  };

  struct Value
  {
    __host__ __device__ Value(int initial, int* destroyed)
        : value(initial), destroyed(destroyed)
    {
    }

    __host__ __device__ ~Value()
    {
      if(destroyed)
      {
#if defined(__CUDA_ARCH__)
        atomicAdd(destroyed, 1);
#else
        ++*destroyed;
#endif
      }
    }

    int value;
    int* destroyed;
  };

  __global__ void device_lifetime(int* out, int* destroyed)
  {
    Value* values = cu_managed::allocate_raw_array<Value>(3);
    for(int i = 0; i < 3; ++i)
      cu_managed::construct_at(values + i, i + 1, destroyed);
    out[0] = values[0].value;
    out[1] = values[2].value;
    cu_managed::destroy_range(values, values + 3);
    cu_managed::deallocate_raw_array(values);
  }

  __global__ void device_raw_array(int* out)
  {
    auto first = cu_managed::make_managed_raw_array<int>(2);
    auto second = cu_managed::make_managed_raw_array<int>(3);
    first.swap(second);
    cu_managed::construct_at(first.data(), 21);
    auto moved = std::move(first);
    out[1] = static_cast<int>(moved.size());
    auto released = moved.release();
    if(released)
      cu_managed::deallocate_raw(released);

    auto values = cu_managed::make_managed_raw_array<int>(3);
    cu_managed::construct_at(values.data(), 5);
    cu_managed::construct_at(values.data() + 1, 6);
    cu_managed::construct_at(values.data() + 2, 7);
    out[0] = values.data()[0] + values.data()[2];
    cu_managed::destroy_range(values.data(), values.data() + values.size());
  }

  __global__ void device_default_and_relocate(int* out)
  {
    alignas(int) unsigned char raw[sizeof(int)];
    for(int i = 0; i < static_cast<int>(sizeof(int)); ++i)
      raw[i] = 0x5A;
    int* value = cu_managed::default_construct_at(reinterpret_cast<int*>(raw));
    int preserved = 1;
    for(int i = 0; i < static_cast<int>(sizeof(int)); ++i)
      preserved = preserved && raw[i] == 0x5A;
    out[0] = preserved;
    cu_managed::destroy_at(value);

    for(int i = 0; i < static_cast<int>(sizeof(int)); ++i)
      raw[i] = 0;
    value = cu_managed::construct_at<int>(reinterpret_cast<int*>(raw));
    int zeroed = 1;
    for(int i = 0; i < static_cast<int>(sizeof(int)); ++i)
      zeroed = zeroed && raw[i] == 0;
    out[1] = zeroed;
    cu_managed::destroy_at(value);

    alignas(RelocateValue) unsigned char storage[sizeof(RelocateValue)];
    RelocateValue source(23);
    RelocateValue* destination = reinterpret_cast<RelocateValue*>(storage);
    cu_managed::relocate_construct(destination, source);
    out[2] = destination->value;
    out[3] = source.value;
    cu_managed::destroy_at(destination);

    alignas(ThrowingMoveValue) unsigned char throwing_storage[
        sizeof(ThrowingMoveValue)];
    ThrowingMoveValue throwing_source(31);
    ThrowingMoveValue* throwing_destination =
        reinterpret_cast<ThrowingMoveValue*>(throwing_storage);
    cu_managed::relocate_construct(throwing_destination, throwing_source);
    out[4] = throwing_destination->value;
    out[5] = throwing_source.value;
    cu_managed::destroy_at(throwing_destination);
  }

  __global__ void device_raii_allocation(int* out)
  {
    auto owner = cu_managed::make_managed_raw_allocation<
        cu_managed::allocation_fallback::none>(sizeof(int));
    int* value = static_cast<int*>(owner.get());
    cu_managed::construct_at(value, 95);
    out[0] = *value;
    cu_managed::destroy_at(value);
  }

  __global__ void device_raw_handle(int* out)
  {
    auto allocation =
        cu_managed::allocate_raw<cu_managed::allocation_fallback::none>(
            sizeof(int));
    int* value = static_cast<int*>(allocation.get());
    cu_managed::construct_at(value, 93);
    out[0] = *value;
    cu_managed::destroy_at(value);
    cu_managed::deallocate_raw(allocation);
  }

  __global__ void device_raw_allocation(int* out)
  {
    auto allocation =
        cu_managed::allocate_raw<cu_managed::allocation_fallback::none>(
            sizeof(int));
    int* value = static_cast<int*>(allocation.get());
    cu_managed::construct_at(value, 91);
    out[0] = *value;
    cu_managed::destroy_at(value);
    cu_managed::deallocate_raw(allocation);
  }
}

TEST(MemoryHelpers, LifetimeAndAllocationFallback)
{
  if(cu_managed::host::heapInitialized())
    cu_managed::host::destroyHeap();

  EXPECT_EQ(cu_managed_memory_link_probe(), 0);

  // No heap: explicit fallback uses malloc and remains constructible.
  auto fallback_allocation =
      cu_managed::allocate_raw<cu_managed::allocation_fallback::host_malloc>(
          sizeof(int));
  int* fallback = static_cast<int*>(fallback_allocation.get());
  ASSERT_NE(fallback, nullptr);
  EXPECT_EQ(fallback_allocation.source,
            cu_managed::allocation_source::host_malloc);
  cu_managed::construct_at(fallback, 17);
  EXPECT_EQ(*fallback, 17);
  cu_managed::destroy_at(fallback);
  cu_managed::deallocate_raw(fallback_allocation);

  alignas(int) unsigned char host_bytes[sizeof(int)];
  for(std::size_t i = 0; i < sizeof(int); ++i)
    host_bytes[i] = 0x5A;
  int* defaulted = cu_managed::default_construct_at(
      reinterpret_cast<int*>(host_bytes));
  for(std::size_t i = 0; i < sizeof(int); ++i)
    EXPECT_EQ(host_bytes[i], 0x5A);
  cu_managed::destroy_at(defaulted);

  for(std::size_t i = 0; i < sizeof(int); ++i)
    host_bytes[i] = 0;
  int* zeroed = cu_managed::construct_at<int>(
      reinterpret_cast<int*>(host_bytes));
  for(std::size_t i = 0; i < sizeof(int); ++i)
    EXPECT_EQ(host_bytes[i], 0);
  cu_managed::destroy_at(zeroed);

  alignas(RelocateValue) unsigned char host_storage[sizeof(RelocateValue)];
  RelocateValue relocate_source(29);
  RelocateValue* relocated = reinterpret_cast<RelocateValue*>(host_storage);
  cu_managed::relocate_construct(relocated, relocate_source);
  EXPECT_EQ(relocated->value, 29);
  EXPECT_EQ(relocate_source.value, -1);
  cu_managed::destroy_at(relocated);

  alignas(ThrowingMoveValue) unsigned char throwing_storage[
      sizeof(ThrowingMoveValue)];
  ThrowingMoveValue throwing_source(31);
  ThrowingMoveValue* throwing_destination =
      reinterpret_cast<ThrowingMoveValue*>(throwing_storage);
  cu_managed::relocate_construct(throwing_destination, throwing_source);
  EXPECT_EQ(throwing_destination->value, 31);
  EXPECT_EQ(throwing_source.value, 31);
  cu_managed::destroy_at(throwing_destination);

  auto allocation_owner = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(sizeof(int));
  ASSERT_TRUE(allocation_owner);
  EXPECT_EQ(allocation_owner.source(),
            cu_managed::allocation_source::host_malloc);
  int* allocation_value =
      static_cast<int*>(allocation_owner.get());
  cu_managed::construct_at(allocation_value, 71);
  EXPECT_EQ(*allocation_value, 71);
  auto moved_owner = std::move(allocation_owner);
  EXPECT_FALSE(allocation_owner);
  EXPECT_EQ(moved_owner.get(), allocation_value);
  cu_managed::destroy_at(allocation_value);
  auto released_owner = moved_owner.release();
  EXPECT_FALSE(moved_owner);
  EXPECT_EQ(released_owner.source,
            cu_managed::allocation_source::host_malloc);
  cu_managed::deallocate_raw(released_owner);

  auto reset_owner = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(sizeof(int));
  auto replacement = cu_managed::allocate_raw<
      cu_managed::allocation_fallback::host_malloc>(sizeof(int));
  reset_owner.reset(replacement);
  EXPECT_EQ(reset_owner.get(), replacement.get());
  EXPECT_EQ(reset_owner.source(), replacement.source);

  auto swap_first = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(sizeof(int));
  auto swap_second = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(2 * sizeof(int));
  void* swap_first_pointer = swap_first.get();
  void* swap_second_pointer = swap_second.get();
  swap_first.swap(swap_second);
  EXPECT_EQ(swap_first.get(), swap_second_pointer);
  EXPECT_EQ(swap_second.get(), swap_first_pointer);

  auto assign_target = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(sizeof(int));
  auto assign_source = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(2 * sizeof(int));
  void* assign_source_pointer = assign_source.get();
  assign_target = std::move(assign_source);
  EXPECT_EQ(assign_target.get(), assign_source_pointer);
  EXPECT_FALSE(assign_source);

  auto cross_owner = cu_managed::make_managed_raw_allocation<
      cu_managed::allocation_fallback::host_malloc>(sizeof(int));
  ASSERT_TRUE(cross_owner);
  EXPECT_EQ(cross_owner.source(),
            cu_managed::allocation_source::host_malloc);

  auto fallback_array =
      cu_managed::make_managed_raw_array<int,
          cu_managed::allocation_fallback::host_malloc>(3);
  ASSERT_EQ(fallback_array.size(), 3u);
  ASSERT_TRUE(fallback_array);
  cu_managed::construct_at(fallback_array.data(), 61);
  EXPECT_EQ(fallback_array.data()[0], 61);
  cu_managed::destroy_at(fallback_array.data());

  auto fallback_raw =
      cu_managed::allocate_raw<cu_managed::allocation_fallback::host_malloc>(
          sizeof(int));
  ASSERT_NE(fallback_raw.get(), nullptr);
  EXPECT_EQ(fallback_raw.source,
            cu_managed::allocation_source::host_malloc);

  EXPECT_THROW(
      (cu_managed::allocate_raw<cu_managed::allocation_fallback::host_malloc>(
          sizeof(int), 3)),
      std::bad_alloc);

  EXPECT_THROW(
      (cu_managed::allocate_raw<cu_managed::allocation_fallback::none>(
          sizeof(int))),
      std::bad_alloc);

  if(!cu_managed::host::available())
  {
    cross_owner.reset();
    fallback_array.reset();
    cu_managed::deallocate_raw(fallback_raw);
    return;
  }

  cu_managed::host::initHeap(8U * 1024U * 1024U);
  cross_owner.reset();
  fallback_array.reset();
  cu_managed::deallocate_raw(fallback_raw);

  static_assert(cu_managed::is_heap_aligned_v<int>);
  static_assert(cu_managed::is_heap_aligned<int>());

  auto managed_raw =
      cu_managed::allocate_raw<cu_managed::allocation_fallback::host_malloc>(
          sizeof(int));
  ASSERT_NE(managed_raw.get(), nullptr);
  EXPECT_EQ(managed_raw.source,
            cu_managed::allocation_source::managed_heap);
  cu_managed::deallocate_raw(managed_raw);

  auto host_required_allocation =
      cu_managed::allocate_raw<cu_managed::allocation_fallback::none>(
          sizeof(int));
  int* host_required = static_cast<int*>(host_required_allocation.get());
  ASSERT_NE(host_required, nullptr);
  cu_managed::construct_at(host_required, 19);
  EXPECT_EQ(*host_required, 19);
  cu_managed::destroy_at(host_required);
  cu_managed::deallocate_raw(host_required_allocation);

  auto raw_values = cu_managed::make_managed_raw_array<int>(4);
  ASSERT_EQ(raw_values.size(), 4u);
  ASSERT_TRUE(raw_values);
  cu_managed::construct_at(raw_values.data(), 11);
  cu_managed::construct_at(raw_values.data() + 3, 14);
  EXPECT_EQ(raw_values.data()[0], 11);
  EXPECT_EQ(raw_values.data()[3], 14);
  cu_managed::destroy_at(raw_values.data());
  cu_managed::destroy_at(raw_values.data() + 3);
  raw_values.reset();
  EXPECT_FALSE(raw_values);

  auto first_raw = cu_managed::make_managed_raw_array<int>(2);
  auto second_raw = cu_managed::make_managed_raw_array<int>(3);
  first_raw.swap(second_raw);
  EXPECT_EQ(first_raw.size(), 3u);
  EXPECT_EQ(second_raw.size(), 2u);
  auto moved_raw = std::move(first_raw);
  EXPECT_FALSE(first_raw);
  EXPECT_EQ(moved_raw.size(), 3u);
  auto released_raw = moved_raw.release();
  ASSERT_TRUE(released_raw);
  EXPECT_FALSE(moved_raw);
  cu_managed::deallocate_raw(released_raw);

  Value* values = cu_managed::allocate_raw_array<Value>(2);
  int host_destroyed = 0;
  cu_managed::construct_at(values, 3, &host_destroyed);
  cu_managed::construct_at(values + 1, 4, &host_destroyed);
  cu_managed::destroy_range(values, values + 2);
  EXPECT_EQ(host_destroyed, 2);
  cu_managed::deallocate_raw_array(values);

  int* out = nullptr;
  int* destroyed = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 2 * sizeof(int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&destroyed), sizeof(int)),
            cudaSuccess);
  *destroyed = 0;

  device_lifetime<<<1, 1>>>(out, destroyed);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 3);
  EXPECT_EQ(*destroyed, 3);

  device_raw_allocation<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 91);

  device_raw_array<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 12);
  EXPECT_EQ(out[1], 3);

  device_raw_handle<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 93);

  device_raii_allocation<<<1, 1>>>(out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 95);

  int* checks = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&checks), 6 * sizeof(int)),
            cudaSuccess);
  device_default_and_relocate<<<1, 1>>>(checks);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(checks[0], 1);
  EXPECT_EQ(checks[1], 1);
  EXPECT_EQ(checks[2], 23);
  EXPECT_EQ(checks[3], -1);
  EXPECT_EQ(checks[4], 31);
  EXPECT_EQ(checks[5], 31);
  cudaFree(checks);

  cudaFree(out);
  cudaFree(destroyed);
  cu_managed::host::destroyHeap();
}
