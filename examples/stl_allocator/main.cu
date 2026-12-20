// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// STL-allocator example: a std::vector<int> whose element storage lives on the
// managed heap, consumed directly by a CUDA kernel. The vector object itself
// remains a host object; only its element buffer is device-accessible.

#include <cu_managed/stl_allocator.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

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

  cu_managed::host::initHeap(8U * 1024U * 1024U);
  {
    std::vector<int, cu_managed::stl_allocator<int>> values(8);
    for(int i = 0; i < 8; ++i)
      values[static_cast<std::size_t>(i)] = i;

    addOne<<<1, 8>>>(values.data(), values.size());
    if(cudaDeviceSynchronize() != cudaSuccess)
      return 1;

    std::printf("vector data after kernel:");
    for(int value : values)
      std::printf(" %d", value);
    std::printf("\n");
  }
  cu_managed::host::destroyHeap();
  return 0;
}
