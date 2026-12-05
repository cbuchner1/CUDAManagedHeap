#pragma once

#include "allocator.cuh"

// Replacement is enabled by default. Define CMH_DO_NOT_REPLACE_HEAP=1 before
// the first inclusion of this header to include it without replacing device
// new/delete. If only the allocator is needed, include allocator.cuh instead.
// Configuration macros (CMH_MIN_CHUNK_SIZE and CMH_NEWDELETE_HEAPARGS) must
// also be consistent across all translation units.
#ifndef CMH_DO_NOT_REPLACE_HEAP
#define CMH_DO_NOT_REPLACE_HEAP 0
#endif

#if !CMH_DO_NOT_REPLACE_HEAP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

// Global device-side new/delete redirection for a single managed heap.
//
// This header only works when the including translation unit is compiled with
// relocatable device code and the program is device-linked:
//   nvcc:  -rdc=true (plus -dlink)
//   clang: -fgpu-rdc
//
// All translation units must use the same heap configuration and must be part
// of the same device link.
#if defined(__CUDACC__) && \
    !defined(__CUDACC_RDC__) && !defined(__CLANG_RDC__)
#error "cu_managed/heap.cuh requires relocatable device code/device linking"
#endif

#ifndef CMH_NEWDELETE_HEAPARGS
#define CMH_NEWDELETE_HEAPARGS 16384, 8, 16, 2, true, true
#endif

namespace cu_managed
{
  using heap_t = cu_managed::Allocator<CMH_NEWDELETE_HEAPARGS>;

  // One host and one device pointer for the whole device-linked program.
  inline heap_t* hostHeap = nullptr;
  inline __device__ heap_t* deviceHeap = nullptr;

  inline void initHeap(size_t memsize = 8U * 1024U * 1024U)
  {
    hostHeap = new heap_t(memsize);
    CUDA_CHECKED_CALL(cudaMemcpyToSymbol(
        deviceHeap, &hostHeap, sizeof(heap_t*), 0, cudaMemcpyHostToDevice));
  }

  inline void destroyHeap()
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

#if defined(__CUDA_ARCH__)
// Clang's CUDA <new> wrapper implements device new/delete by calling
// ::malloc/::free. Redirect those here instead of redefining the operators,
// which Clang already defines in its wrapper.
__device__ inline void* malloc(std::size_t count) __THROW
{
  return cu_managed::allocDevice(count);
}

__device__ inline void free(void* p) __THROW
{
  cu_managed::freeDevice(p);
}
#endif

#if !defined(__clang__)
// Global device replacements. They must be visible in every translation unit
// that uses new/delete; device linking alone does not redirect calls that only
// see a declaration. Clang already defines these in its CUDA <new> wrapper and
// routes them through the malloc/free overrides above.
__device__ inline void* operator new(std::size_t count)
{
  return cu_managed::allocDevice(count);
}

__device__ inline void* operator new[](std::size_t count)
{
  return cu_managed::allocDevice(count);
}

__device__ inline void operator delete(void* p) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete[](void* p) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete(void* p, std::size_t) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete[](void* p, std::size_t) noexcept
{
  cu_managed::freeDevice(p);
}
#endif

#endif // !CMH_DO_NOT_REPLACE_HEAP
