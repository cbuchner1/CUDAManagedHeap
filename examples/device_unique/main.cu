// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Device-local unique ownership: the object is created, used, and destroyed
// inside the kernel. Host code never owns or deletes it.

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>

#include <cstdio>

struct Payload
{
  __host__ __device__ explicit Payload(int initial) : value(initial) {}
  __host__ __device__ ~Payload() {}
  int value;
};

__global__ void useDeviceUnique(int* out)
{
  auto payload = cu_managed::make_device_unique<Payload>(29);
  out[0] = payload->value;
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
    if(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(int)) !=
       cudaSuccess)
      return 1;
    useDeviceUnique<<<1, 1>>>(out);
    if(cudaDeviceSynchronize() != cudaSuccess)
      return 1;
    std::printf("device-unique value: %d\n", *out);
    cudaFree(out);
  }
  cu_managed::host::destroyHeap();
  return 0;
}
