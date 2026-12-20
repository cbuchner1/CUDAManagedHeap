// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/atomic.cuh>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <thread>

namespace
{
  __global__ void device_atomic(unsigned int* shared, unsigned int* out)
  {
    cu_managed::system_atomic_ref<unsigned int> ref(*shared);
    out[0] = ref.fetch_add(1u);
    out[1] = ref.exchange(10u);
    ref.store(12u, std::memory_order_release);
    out[2] = ref.load(std::memory_order_acquire);

    unsigned int expected = 12u;
    out[3] = ref.compare_exchange_strong(expected, 13u) ? 1u : 0u;
    out[4] = expected;
    out[5] = ref.fetch_min(11u);
    out[6] = ref.fetch_max(20u);

    unsigned int local = 5u;
    cu_managed::system_atomic_ref<unsigned int, true> local_ref(local);
    out[7] = local_ref.fetch_add(2u);
    out[8] = local_ref.exchange(9u);
    local_ref.store(12u, std::memory_order_release);
    out[9] = local_ref.load(std::memory_order_acquire);
    unsigned int local_expected = 12u;
    out[10] = local_ref.compare_exchange_strong(local_expected, 13u) ? 1u : 0u;
    out[11] = local_ref.fetch_sub(1u);
    out[12] = local_ref.fetch_max(20u);
    out[13] = local_ref.fetch_min(10u);
    out[14] = local_ref.fetch_and(11u);
    out[15] = local_ref.fetch_or(4u);
    out[16] = local_ref.fetch_xor(2u);
    out[17] = local;
    local_expected = 0u;
    out[18] = local_ref.compare_exchange_strong(local_expected, 1u) ? 1u : 0u;
    local_expected = 12u;
    bool local_weak = false;
    while(!local_weak)
    {
      local_weak = local_ref.compare_exchange_weak(
          local_expected, 14u, std::memory_order_acq_rel,
          std::memory_order_relaxed);
      if(!local_weak)
        local_expected = local_ref.load();
    }
    out[19] = local;
    cu_managed::system_fence();
  }

  __global__ void device_negative_zero(float* value, unsigned int* out)
  {
    cu_managed::system_atomic_ref<float> ref(*value);
    out[0] = __float_as_uint(ref.load());
    out[1] = __float_as_uint(*value);
    float expected = -0.0f;
    out[2] = ref.compare_exchange_strong(expected, 1.0f) ? 1u : 0u;
    out[3] = __float_as_uint(*value);
  }

  __global__ void device_typed(long long* integer_value, double* double_value)
  {
    cu_managed::system_atomic_ref<long long> integer_ref(*integer_value);
    integer_ref.fetch_add(2);
    integer_ref.store(integer_ref.load() + 3);

    cu_managed::system_atomic_ref<double> double_ref(*double_value);
    const double next = double_ref.load() + 1.5;
    double_ref.store(next);
  }

  __global__ void increment_atomic(unsigned int* shared)
  {
    cu_managed::system_atomic_ref<unsigned int> ref(*shared);
    ref.fetch_add(1u);
  }

  __global__ void device_relaxed_atomic(unsigned int* shared,
                                        unsigned int* out)
  {
    cu_managed::system_atomic_ref<unsigned int, false> ref(*shared);
    out[0] = ref.load();
    out[1] = ref.fetch_add(2u);
    out[2] = ref.exchange(10u);
    ref.store(12u);
    out[3] = ref.load();
    unsigned int expected = 12u;
    out[4] = ref.compare_exchange_strong(expected, 13u) ? 1u : 0u;
    out[5] = ref.fetch_sub(1u);
    out[6] = ref.fetch_max(20u);
    out[7] = ref.fetch_min(10u);
    out[8] = ref.fetch_and(11u);
    out[9] = ref.fetch_or(4u);
    out[10] = ref.fetch_xor(2u);
    out[11] = *shared;
    cu_managed::system_fence();
  }
}

TEST(SystemAtomic, HostOperations)
{
  unsigned int value = 0;
  cu_managed::system_atomic_ref<unsigned int> ref(value);

  ref.store(3u);
  EXPECT_EQ(ref.load(), 3u);
  EXPECT_EQ(ref.exchange(5u), 3u);
  EXPECT_EQ(ref.fetch_add(2u), 5u);
  EXPECT_EQ(ref.fetch_sub(1u), 7u);
  EXPECT_EQ(ref.fetch_or(8u), 6u);
  EXPECT_EQ(ref.fetch_and(11u), 14u);
  EXPECT_EQ(ref.fetch_xor(3u), 10u);
  EXPECT_EQ(ref.fetch_min(4u), 9u);
  EXPECT_EQ(ref.fetch_max(15u), 4u);

  double double_value = 3.5;
  cu_managed::system_atomic_ref<double> double_ref(double_value);
  double_ref.store(4.5);
  EXPECT_EQ(double_ref.load(), 4.5);

  int pointer_target = 0;
  void* pointer_value = nullptr;
  cu_managed::system_atomic_ref<void*> pointer_ref(pointer_value);
  pointer_ref.store(&pointer_target);
  EXPECT_EQ(pointer_ref.load(), &pointer_target);

  float negative_zero = -0.0f;
  cu_managed::system_atomic_ref<float> float_ref(negative_zero);
  const float loaded_negative_zero = float_ref.load();
  EXPECT_TRUE(std::signbit(loaded_negative_zero));
  EXPECT_TRUE(std::signbit(negative_zero));

  ref.store(20u);
  EXPECT_EQ(ref.fetch_min(10u, std::memory_order_relaxed), 20u);
  ref.store(5u);
  EXPECT_EQ(ref.fetch_max(15u, std::memory_order_release), 5u);

  unsigned int weak_expected = 5u;
  if(ref.compare_exchange_weak(weak_expected, 6u,
                               std::memory_order_acq_rel,
                               std::memory_order_relaxed))
    EXPECT_EQ(ref.load(), 6u);
  cu_managed::system_fence();

  unsigned int expected = 15u;
  EXPECT_TRUE(ref.compare_exchange_strong(expected, 20u));
  EXPECT_EQ(expected, 15u);
  EXPECT_EQ(ref.load(), 20u);
  expected = 0u;
  EXPECT_FALSE(ref.compare_exchange_strong(expected, 30u));
  EXPECT_EQ(expected, 20u);
  EXPECT_EQ(ref.load(), 20u);
}

TEST(SystemAtomic, DeviceOperations)
{
  int count = 0;
  if(cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    GTEST_SKIP() << "no CUDA device";

  unsigned int* shared = nullptr;
  unsigned int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&shared), sizeof(unsigned int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 20 * sizeof(unsigned int)),
            cudaSuccess);
  *shared = 0;

  device_atomic<<<1, 1>>>(shared, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 0u);
  EXPECT_EQ(out[1], 1u);
  EXPECT_EQ(out[2], 12u);
  EXPECT_EQ(out[3], 1u);
  EXPECT_EQ(out[4], 12u);
  EXPECT_EQ(out[5], 13u);
  EXPECT_EQ(out[6], 11u);
  EXPECT_EQ(out[7], 5u);
  EXPECT_EQ(out[8], 7u);
  EXPECT_EQ(out[9], 12u);
  EXPECT_EQ(out[10], 1u);
  EXPECT_EQ(out[11], 13u);
  EXPECT_EQ(out[12], 12u);
  EXPECT_EQ(out[13], 20u);
  EXPECT_EQ(out[14], 10u);
  EXPECT_EQ(out[15], 10u);
  EXPECT_EQ(out[16], 14u);
  EXPECT_EQ(out[17], 12u);
  EXPECT_EQ(out[18], 0u);
  EXPECT_EQ(out[19], 14u);

  long long* integer_value = nullptr;
  double* double_value = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&integer_value), sizeof(long long)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&double_value), sizeof(double)),
            cudaSuccess);
  *integer_value = 4;
  *double_value = 2.5;
  device_typed<<<1, 1>>>(integer_value, double_value);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(*integer_value, 9);
  EXPECT_EQ(*double_value, 4.0);
  cudaFree(integer_value);
  cudaFree(double_value);

  float* negative_zero = nullptr;
  unsigned int* bits = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&negative_zero), sizeof(float)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&bits), 4 * sizeof(unsigned int)),
            cudaSuccess);
  *negative_zero = -0.0f;
  device_negative_zero<<<1, 1>>>(negative_zero, bits);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(bits[0], 0x80000000u);
  EXPECT_EQ(bits[1], 0x80000000u);
  EXPECT_EQ(bits[2], 1u);
  EXPECT_EQ(bits[3], 0x3f800000u);
  cudaFree(negative_zero);
  cudaFree(bits);

  cudaFree(shared);
  cudaFree(out);
}

TEST(SystemAtomic, RelaxedDirectMode)
{
  unsigned int value = 0;
  cu_managed::system_atomic_ref<unsigned int, false> ref(value);
  ref.store(5u);
  EXPECT_EQ(ref.fetch_add(2u), 5u);
  EXPECT_EQ(ref.exchange(10u), 7u);
  unsigned int expected = 10u;
  EXPECT_TRUE(ref.compare_exchange_strong(expected, 11u));
  EXPECT_EQ(ref.fetch_min(9u), 11u);
  EXPECT_EQ(ref.fetch_max(20u), 9u);
  EXPECT_EQ(ref.fetch_and(11u), 20u);
  EXPECT_EQ(ref.fetch_or(4u), 0u);
  EXPECT_EQ(ref.fetch_xor(2u), 4u);
  EXPECT_EQ(ref.load(), 6u);
  cu_managed::system_fence();

  int count = 0;
  if(cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    GTEST_SKIP() << "no CUDA device";

  unsigned int* shared = nullptr;
  unsigned int* out = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&shared), sizeof(unsigned int)),
            cudaSuccess);
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&out), 12 * sizeof(unsigned int)),
            cudaSuccess);
  *shared = 0;

  device_relaxed_atomic<<<1, 1>>>(shared, out);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(out[0], 0u);
  EXPECT_EQ(out[1], 0u);
  EXPECT_EQ(out[2], 2u);
  EXPECT_EQ(out[3], 12u);
  EXPECT_EQ(out[4], 1u);
  EXPECT_EQ(out[5], 13u);
  EXPECT_EQ(out[6], 12u);
  EXPECT_EQ(out[7], 20u);
  EXPECT_EQ(out[8], 10u);
  EXPECT_EQ(out[9], 10u);
  EXPECT_EQ(out[10], 14u);
  EXPECT_EQ(out[11], 12u);

  cudaFree(shared);
  cudaFree(out);
}

TEST(SystemAtomic, HostDeviceConcurrentIncrement)
{
  int count = 0;
  if(cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
    GTEST_SKIP() << "no CUDA device";

  unsigned int* shared = nullptr;
  ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void**>(&shared), sizeof(unsigned int)),
            cudaSuccess);
  *shared = 0;

  constexpr unsigned int iterations = 10000;
  std::thread host([&]() {
    cu_managed::system_atomic_ref<unsigned int> ref(*shared);
    for(unsigned int i = 0; i < iterations; ++i)
      ref.fetch_add(1u);
  });
  increment_atomic<<<32, 128>>>(shared);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  host.join();

  EXPECT_EQ(*shared, iterations + 32u * 128u);
  cudaFree(shared);
}
