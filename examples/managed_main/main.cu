// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Demonstrates the cu_managed_main header from <cu_managed/main.cuh>. The
// header supplies main() and runs cu_managed_main() on a pinned-stack worker;
// heap ownership is intentionally composed by the application.

#define CU_MANAGED_MAIN
#include <cu_managed/main.cuh>

#include <cuda_runtime.h>

#include <cstdio>

struct PinnedValue
{
  __host__ __device__ explicit PinnedValue(int initial) : value(initial) {}
  __host__ __device__ int doubled() const { return value * 2; }
  int value;
};

__global__ void processPinnedValue(PinnedValue* value)
{
  value->value = value->doubled();
}

int cu_managed_main(int, char**)
{
  int device = 0;
  if(cudaGetDevice(&device) != cudaSuccess || device < 0)
  {
    std::printf("This example requires a CUDA device.\n");
    return 0;
  }

  // This is an ordinary automatic local. cu_managed_main runs on a pinned,
  // CUDA-mapped stack, so its address is usable from the kernel.
  PinnedValue local(21);
  processPinnedValue<<<1, 1>>>(cu_managed::pinned_device_pointer(&local));
  const cudaError_t error = cudaDeviceSynchronize();
  if(error != cudaSuccess || local.value != 42)
  {
    std::fprintf(stderr, "pinned value processing failed: %s\n",
                 cudaGetErrorString(error));
    return 1;
  }

  std::printf("pinned value: %d\n", local.value);
  return 0;
}
