// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <exception>

static_assert(cu_managed::heap_config::pagesize == 4096,
              "non-default CUDA consumer did not receive its generated config");

__global__ void writeValue(int* value)
{
  *value = 43;
}

int main()
{
  int deviceCount = 0;
  if(cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
  {
    std::puts("non-default CUDA consumer: no CUDA device (skipped)");
    return 0;
  }

  try
  {
    cu_managed::host::initHeap(8U * 1024U * 1024U);
    int* value = static_cast<int*>(cu_managed::host::allocate(sizeof(int)));
    if(value == nullptr)
      return 2;
    writeValue<<<1, 1>>>(value);
    if(cudaDeviceSynchronize() != cudaSuccess || *value != 43)
      return 3;
    cu_managed::host::deallocate(value);
    cu_managed::host::destroyHeap();
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "non-default CUDA consumer failed: %s\n",
                 error.what());
    return 4;
  }

  std::puts("non-default CUDA consumer: success");
  return 0;
}
