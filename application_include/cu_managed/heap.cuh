// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cu_managed/global_heap.cuh>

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
// Shared array-allocation core for both compilers. arrayCookieOverhead is 0
// for clang (Its Itanium ABI includes the cookie in the requested size) and
// dataAlignment for nvcc (which writes the cookie in front of the returned
// pointer).
__device__ inline void* allocDeviceArray(std::size_t count)
{
  char* base = static_cast<char*>(
      cu_managed::allocDevice(count + cu_managed::arrayCookieOverhead));
  return base + cu_managed::arrayCookieOverhead;
}

__device__ inline void freeDeviceArray(void* p)
{
  if (p != nullptr)
    cu_managed::freeDevice(
        static_cast<char*>(p) - cu_managed::arrayCookieOverhead);
}

#if defined(__clang__)
// Clang's CUDA <new> wrapper implements device new/delete by calling
// ::malloc/::free. Redirect those here instead of redefining the operators,
// which Clang already defines in its wrapper.
__device__ inline void* malloc(std::size_t count) __THROW
{
  return allocDeviceArray(count);
}

__device__ inline void free(void* p) __THROW
{
  freeDeviceArray(p);
}

#else
// nvcc global device replacements. They must be visible in every translation
// unit that uses new/delete; device linking alone does not redirect calls that
// only see a declaration. The __CUDA_ARCH__ guard keeps the nvcc host pass
// from replacing host new/delete.
__device__ inline void* operator new(std::size_t count)
{
  return cu_managed::allocDevice(count);
}

__device__ inline void* operator new[](std::size_t count)
{
  return allocDeviceArray(count);
}

__device__ inline void operator delete(void* p) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete[](void* p) noexcept
{
  freeDeviceArray(p);
}

__device__ inline void operator delete(void* p, std::size_t) noexcept
{
  cu_managed::freeDevice(p);
}

__device__ inline void operator delete[](void* p, std::size_t) noexcept
{
  freeDeviceArray(p);
}
#endif
#endif

#endif // CU_MANAGED_REPLACE_DEVICE_NEW_DELETE
