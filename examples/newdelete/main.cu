// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/heap.cuh>

#include <cstdio>

void launchAllocateInt(int** out);
void launchAllocateArray(int** out);
void launchNewDelete(int* out);
void launchDeleteArray(int* values);

int main()
{
  cu_managed::initHeap();

  int** managed_int = nullptr;
  int** managed_array = nullptr;
  int* managed_sum = nullptr;
  CUDA_CHECKED_CALL(cudaMallocManaged(reinterpret_cast<void**>(&managed_int),
                                      sizeof(int*)));
  CUDA_CHECKED_CALL(cudaMallocManaged(reinterpret_cast<void**>(&managed_array),
                                      sizeof(int*)));
  CUDA_CHECKED_CALL(cudaMallocManaged(reinterpret_cast<void**>(&managed_sum),
                                      sizeof(int)));
  *managed_int = nullptr;
  *managed_array = nullptr;
  *managed_sum = 0;

  const size_t before = cu_managed::detail::hostHeap->getAvailableBytes();

  launchAllocateInt(managed_int);
  launchAllocateArray(managed_array);
  launchNewDelete(managed_sum);
  CUDA_CHECKED_CALL(cudaDeviceSynchronize());

  bool ok = (*managed_int != nullptr) && (*managed_array != nullptr);
  ok = ok && (**managed_int == 123);
  for (int i = 0; ok && i < 8; ++i)
    ok = ok && ((*managed_array)[i] == i * 7);
  ok = ok && (*managed_sum == 36);

  if (!ok)
  {
    std::fprintf(stderr, "device new/delete verification failed\n");
    return 1;
  }

  cu_managed::detail::hostHeap->dealloc(*managed_int);
  // Array allocations reserve room for nvcc's element-count cookie, so their
  // pointers must be released with device delete[] rather than a raw dealloc.
  launchDeleteArray(*managed_array);
  CUDA_CHECKED_CALL(cudaDeviceSynchronize());

  const size_t after = cu_managed::detail::hostHeap->getAvailableBytes();
  if (after != before)
  {
    std::fprintf(stderr, "heap did not return to its initial state: %zu != %zu\n",
                 after, before);
    return 1;
  }

  cudaFree(managed_int);
  cudaFree(managed_array);
  cudaFree(managed_sum);
  cu_managed::destroyHeap();
  std::printf("cudamanagedheap_newdelete: success\n");
  return 0;
}
