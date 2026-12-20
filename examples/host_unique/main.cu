// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <cstdio>

struct ManagedPair
{
  float x;
  float y;
};

__global__ void scaleManagedPair(ManagedPair* vector, float factor)
{
  vector->x *= factor;
  vector->y *= factor;
}

int main()
{
  cu_managed::initHeap();

  {
    // Construct a function-local object in managed memory. The unique_ptr
    // keeps it alive until the kernel has finished.
    auto vector = cu_managed::make_host_unique<ManagedPair>();
    vector->x = 1.5f;
    vector->y = 2.5f;

    scaleManagedPair<<<1, 1>>>(vector.get(), 2.0f);
    const cudaError_t error = cudaDeviceSynchronize();
    if(error != cudaSuccess || vector->x != 3.0f || vector->y != 5.0f)
    {
      std::fprintf(stderr, "managed unique object failed: %s\n",
                   cudaGetErrorString(error));
      return 1;
    }
  }

  cu_managed::destroyHeap();
  std::printf("cudamanagedheap_host_unique: success\n");
  return 0;
}
