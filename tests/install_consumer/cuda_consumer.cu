// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <exception>

__global__ void writeValue(int* value)
{
  *value = 42;
}

int main()
{
  int deviceCount = 0;
  if(cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
  {
    std::puts("cuda consumer: no CUDA device (skipped)");
    return 0;
  }

  try
  {
    cu_managed::host::initHeap(8U * 1024U * 1024U);
    int* value = static_cast<int*>(cu_managed::host::allocate(sizeof(int)));
    if(value == nullptr)
      return 2;

    writeValue<<<1, 1>>>(value);
    if(cudaDeviceSynchronize() != cudaSuccess || *value != 42)
      return 3;

    cu_managed::host::deallocate(value);
    cu_managed::host::destroyHeap();
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "cuda consumer failed: %s\n", error.what());
    return 4;
  }

  std::puts("cuda consumer: success");
  return 0;
}
