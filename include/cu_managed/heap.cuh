#pragma once

#include "global_heap.cuh"

// The generated heap configuration records whether device new/delete are
// replaced. Use REPLACE_DEVICE_NEW_DELETE OFF in cu_managed_configure() to
// disable the replacement. The choice is device-link-wide, not per translation
// unit.
#ifndef CU_MANAGED_REPLACE_DEVICE_NEW_DELETE
#define CU_MANAGED_REPLACE_DEVICE_NEW_DELETE 1
#endif

#if CU_MANAGED_REPLACE_DEVICE_NEW_DELETE

#include <cstddef>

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

#if !defined(__clang__) && defined(__CUDA_ARCH__)
// Global device replacements. They must be visible in every translation unit
// that uses new/delete; device linking alone does not redirect calls that only
// see a declaration. Clang already defines these in its CUDA <new> wrapper and
// routes them through the malloc/free overrides above.
//
// The __CUDA_ARCH__ guard is essential with nvcc: its host pass also sees this
// header, and without the guard the definitions would replace the host
// operator new/delete as well, routing host allocations into the device heap.
__device__ inline void* operator new(std::size_t count)
{
  return cu_managed::allocDevice(count);
}

// nvcc places an element-count cookie immediately in front of the pointer
// returned for a device array-new; hand out memory past a reserved area so the
// cookie cannot overwrite the preceding heap chunk. Clang follows the Itanium
// ABI (the cookie is part of the requested size), so this only applies to the
// nvcc replacements below.
__device__ inline void* operator new[](std::size_t count)
{
  char* base = static_cast<char*>(
      cu_managed::allocDevice(count + cu_managed::arrayCookieOverhead));
  return base + cu_managed::arrayCookieOverhead;
}

__device__ inline void operator delete(void* p) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete[](void* p) noexcept
{
  if (p != nullptr)
    cu_managed::freeDevice(static_cast<char*>(p) - cu_managed::arrayCookieOverhead);
}

__device__ inline void operator delete(void* p, std::size_t) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete[](void* p, std::size_t) noexcept
{
  ::operator delete[](p);
}
#endif

#endif // CU_MANAGED_REPLACE_DEVICE_NEW_DELETE
