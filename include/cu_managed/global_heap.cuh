#pragma once

#include "allocator.cuh"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Global host/device access to one managed heap. This header deliberately does
// not replace device new/delete; include heap.cuh for that integration.
//
// All translation units that use the device-side heap must share the same heap
// configuration and participate in the same RDC/device link.
#ifndef CMH_NEWDELETE_HEAPARGS
#define CMH_NEWDELETE_HEAPARGS 16384, 8, 16, 2, true, true
#endif

namespace cu_managed
{
  using heap_t = cu_managed::Allocator<CMH_NEWDELETE_HEAPARGS>;

  // One host and one device pointer for the whole device-linked program.
  inline heap_t* hostHeap = nullptr;
  inline __device__ heap_t* deviceHeap = nullptr;

  __host__ inline void initHeap(size_t memsize = 8U * 1024U * 1024U)
  {
    hostHeap = new heap_t(memsize);
    CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
        deviceHeap, &hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
  }

  __host__ inline void destroyHeap()
  {
    delete hostHeap;
    hostHeap = nullptr;
    CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
        deviceHeap, &hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
  }

  __device__ inline void* allocDevice(std::size_t count)
  {
    if (count > static_cast<std::size_t>(UINT32_MAX))
      __trap();
    const uint32_t bytes = count == 0 ? 1u : static_cast<uint32_t>(count);
    if (deviceHeap == nullptr)
      __trap();
    void* p = deviceHeap->alloc(bytes);
    if (p == nullptr)
      __trap();
    return p;
  }

  __device__ inline void freeDevice(void* p)
  {
    if (p != nullptr && deviceHeap != nullptr)
      deviceHeap->dealloc(p);
  }
}
