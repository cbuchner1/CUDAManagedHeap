// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Device-only shared and weak ownership using device-scope atomics. The host
// never accesses the control block.

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>

#include <cstdio>

struct Payload
{
  __device__ explicit Payload(int initial) : value(initial) {}
  __device__ ~Payload() {}
  int value;
};

__global__ void useDeviceShared(int* out)
{
  auto first = cu_managed::make_device_shared<Payload>(31);
  auto second = first;
  auto weak = first.weak();
  out[0] = second->value;
  out[1] = static_cast<int>(first.use_count());
  first.reset();
  second.reset();
  out[2] = static_cast<int>(weak.use_count());
  out[3] = weak.expired() ? 1 : 0;
}

int main()
{
  if(!cu_managed::host::available())
  {
    std::printf("This example requires a CUDA device with managed memory.\n");
    return 0;
  }

  cu_managed::host::initHeap(8U * 1024U * 1024U);
  {
    int* out = nullptr;
    if(cudaMallocManaged(reinterpret_cast<void**>(&out), 4 * sizeof(int)) !=
       cudaSuccess)
      return 1;
    useDeviceShared<<<1, 1>>>(out);
    if(cudaDeviceSynchronize() != cudaSuccess)
      return 1;
    std::printf("device-shared value: %d (use_count=%d)\n", out[0], out[1]);
    std::printf("device-weak after reset: use_count=%d expired=%d\n",
                out[2], out[3]);
    cudaFree(out);
  }
  cu_managed::host::destroyHeap();
  return 0;
}
