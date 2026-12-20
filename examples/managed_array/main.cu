// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Runtime-sized shared array ownership in managed memory, consumed by a
// CUDA kernel through its element pointer.

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>

#include <cstdio>

using IntArray = cu_managed::managed_shared_ptr<int[]>;

__global__ void addOne(int* data, std::size_t count)
{
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if(index < count)
    data[index] += 1;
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
    auto values = cu_managed::make_managed_shared<int[]>(4);
    for(std::size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<int>(i + 1);

    addOne<<<1, 4>>>(values.data(), values.size());
    const cudaError_t error = cudaDeviceSynchronize();
    if(error != cudaSuccess)
    {
      std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(error));
      status = 1;
    }
    else
    {
      std::printf("managed array after kernel:");
      for(std::size_t i = 0; i < values.size(); ++i)
        std::printf(" %d", values[i]);
      std::printf("\n");
    }
  }
  cu_managed::host::destroyHeap();
  return status;
}
