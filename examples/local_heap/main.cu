// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Local-heap example: one explicitly owned ManagedHeap instance instead of the
// process-wide heap. It demonstrates the explicit-heap allocate/deallocate
// helpers, constructed arrays, make_host_unique_on(), and temporarily redirecting device
// new/delete to the local heap.

#include <cu_managed/global_heap.cuh>
#include <cu_managed/heap.cuh>
#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <stdexcept>

using LocalHeap = cu_managed::AllocatorFor<cu_managed::heap_config>;

struct ManagedPoint
{
  __host__ __device__ ManagedPoint(int x_, int y_) : x(x_), y(y_) {}
  int x;
  int y;
};

struct LocalObject
{
  __host__ __device__ explicit LocalObject(int initial) : value(initial) {}
  int value;
};

__global__ void fillOutput(LocalHeap* heap, int* output, int count)
{
  int* scratch = cu_managed::allocate_array_on<int>(*heap, count);
  for(int i = 0; i < count; ++i)
    scratch[i] = i;
  for(int i = 0; i < count; ++i)
    output[i] = scratch[i] * 2;
  cu_managed::deallocate_array_on(*heap, scratch);
}

// These use the ordinary device new/delete operators. device_heap_scope below
// temporarily redirects those operators to the local heap.
__global__ void createLocalObject(LocalObject** output_p)
{
  *output_p = new LocalObject(77);
}

__global__ void deleteLocalObject(LocalObject* object)
{
  delete object;
}

int main()
{
  int deviceCount = 0;
  int device = 0;
  cudaDeviceProp properties{};
  if(cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0 ||
     cudaGetDevice(&device) != cudaSuccess ||
     cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
     !properties.managedMemory)
  {
    std::printf("This example requires a CUDA device with managed memory.\n");
    return 0;
  }

  try
  {
    // The heap object itself must be in managed memory: its constructor passes
    // `this` to a device init kernel. create() allocates it with the
    // class-specific operator new; the constructor is private so a stack object
    // cannot be created by accident.
    LocalHeap* heap_p = LocalHeap::create(8U * 1024U * 1024U);

    // Host-side explicit-heap allocation.
    int* host_block = static_cast<int*>(
        cu_managed::allocate_on(*heap_p, 4 * sizeof(int)));
    for(int i = 0; i < 4; ++i)
      host_block[i] = 10 + i;
    std::printf("host allocate_on:");
    for(int i = 0; i < 4; ++i)
      std::printf(" %d", host_block[i]);
    std::printf("\n");
    cu_managed::deallocate_on(*heap_p, host_block);

    // Host-side constructed array on the local heap.
    int* host_array = cu_managed::allocate_array_on<int>(*heap_p, 6);
    for(int i = 0; i < 6; ++i)
      host_array[i] = 20 + i;
    std::printf("host allocate_array_on:");
    for(int i = 0; i < 6; ++i)
      std::printf(" %d", host_array[i]);
    std::printf("\n");
    cu_managed::deallocate_array_on(*heap_p, host_array);

    // Device-side explicit-heap array allocation.
    constexpr int count = 8;
    int* output = nullptr;
    if(cudaMallocManaged(reinterpret_cast<void**>(&output),
                         count * sizeof(int)) != cudaSuccess)
      throw std::runtime_error("output allocation failed");
    fillOutput<<<1, 1>>>(heap_p, output, count);
    if(cudaDeviceSynchronize() != cudaSuccess)
      throw std::runtime_error("fillOutput failed");
    std::printf("device allocate_array_on:");
    for(int i = 0; i < count; ++i)
      std::printf(" %d", output[i]);
    std::printf("\n");
    cudaFree(output);

    // Host-side object construction in the local heap. make_host_unique_on() uses the
    // supplied heap for both allocation and the unique_ptr deleter.
    {
      auto point = cu_managed::make_host_unique_on<ManagedPoint>(*heap_p, 3, 4);
      std::printf("point from local heap: %d %d\n", point->x, point->y);
    }

    // Redirect the global device new/delete replacements to the local heap for
    // the duration of this block. The previous device heap is restored when the
    // scope ends.
    {
      cu_managed::device_heap_scope redirect(*heap_p);

      auto slot = static_cast<LocalObject**>(
          cu_managed::allocate_on(*heap_p, sizeof(LocalObject*)));
      *slot = nullptr;

      createLocalObject<<<1, 1>>>(slot);
      if(cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("createLocalObject failed");
      std::printf("device new on local heap: %d\n", (*slot)->value);

      deleteLocalObject<<<1, 1>>>(*slot);
      if(cudaDeviceSynchronize() != cudaSuccess)
        throw std::runtime_error("deleteLocalObject failed");
      *slot = nullptr;
      cu_managed::deallocate_on(*heap_p, slot);
    }

    delete heap_p;
    std::printf("cudamanagedheap_local: success\n");
    return 0;
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "cudamanagedheap_local failed: %s\n", error.what());
    return 1;
  }
}
