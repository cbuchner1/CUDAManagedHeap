// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Host/device mutual exclusion around a managed counter.

#include <cu_managed/host.hpp>
#include <cu_managed/sync.cuh>

#include <cuda_runtime.h>

#include <cstdio>
#include <thread>

struct Counter
{
  cu_managed::system_mutex mutex;
  int value = 0;
};

__global__ void increment(Counter* counter, int iterations)
{
  for(int i = 0; i < iterations; ++i)
  {
    cu_managed::system_lock_guard guard(counter->mutex);
    ++counter->value;
  }
}

int main()
{
  if(!cu_managed::host::available())
  {
    std::printf("This example requires a CUDA device with managed memory.\n");
    return 0;
  }

  int status = 0;
  cu_managed::host::initHeap(8U * 1024U * 1024U);
  {
    Counter* counter = static_cast<Counter*>(
        cu_managed::host::allocate(sizeof(Counter)));
    if(counter == nullptr)
    {
      cu_managed::host::destroyHeap();
      return 1;
    }
    ::new (static_cast<void*>(counter)) Counter();

    constexpr int iterations = 1000;
    std::jthread host([&]() {
      for(int i = 0; i < iterations; ++i)
      {
        cu_managed::system_lock_guard guard(counter->mutex);
        ++counter->value;
      }
    });
    increment<<<2, 32>>>(counter, iterations);
    const cudaError_t error = cudaDeviceSynchronize();
    host.join();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
      status = 1;
    }
    else
    {
      std::printf("system-mutex counter: %d\n", counter->value);
    }

    counter->~Counter();
    cu_managed::host::deallocate(counter);
  }
  cu_managed::host::destroyHeap();
  return status;
}
