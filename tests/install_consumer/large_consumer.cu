// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>

static_assert(cu_managed::heap_config::large_allocations,
              "large consumer did not receive LARGE_ALLOCATIONS");

int main()
{
  int deviceCount = 0;
  if(cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0)
  {
    std::puts("large consumer: no CUDA device (skipped)");
    return 0;
  }

  try
  {
    cu_managed::host::initHeap(8U * 1024U * 1024U,
                               5ULL * 1024ULL * 1024ULL * 1024ULL);

    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    if(cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
      return 2;

    void* block = nullptr;
    if(freeBytes >= 6ULL * 1024ULL * 1024ULL * 1024ULL)
    {
      block = cu_managed::host::allocate(
          static_cast<std::size_t>(UINT32_MAX) + 1U);
      if(block == nullptr)
        return 3;
      cu_managed::host::deallocate(block);
    }

    void* small = cu_managed::host::allocate(64);
    if(small == nullptr)
      return 4;
    cu_managed::host::deallocate(small);
    cu_managed::host::destroyHeap();
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "large consumer failed: %s\n", error.what());
    return 5;
  }

  std::puts("large consumer: success");
  return 0;
}
