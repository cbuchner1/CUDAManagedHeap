// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Host/device shared ownership with a managed control block. The shared
// pointer object is stored in managed memory so the kernel can copy it and
// participate in reference counting; the weak pointer is checked on the host.

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>

#include <cstdio>

struct Payload
{
  __host__ __device__ explicit Payload(int initial) : value(initial) {}
  __host__ __device__ ~Payload() {}
  int value;
};

using SharedPayload = cu_managed::managed_shared_ptr<Payload>;

__global__ void useShared(SharedPayload* slot, int* out)
{
  SharedPayload local = *slot;
  out[0] = local->value;
}

int main()
{
  if(!cu_managed::host::available())
  {
    std::printf("This example requires a CUDA device with managed memory.\n");
    return 0;
  }

  cu_managed::host::initHeap(8U * 1024U * 1024U);
  {
    auto shared = cu_managed::make_managed_shared<Payload>(17);
    auto weak = shared.weak();

    SharedPayload* slot = static_cast<SharedPayload*>(
        cu_managed::host::allocate(sizeof(SharedPayload)));
    if(slot == nullptr)
      return 1;
    ::new (static_cast<void*>(slot)) SharedPayload(shared);

    int* out = nullptr;
    if(cudaMallocManaged(reinterpret_cast<void**>(&out), sizeof(int)) !=
       cudaSuccess)
      return 1;
    useShared<<<1, 1>>>(slot, out);
    if(cudaDeviceSynchronize() != cudaSuccess)
      return 1;

    std::printf("shared value: %d\n", *out);
    if(auto locked = weak.lock())
      std::printf("weak value: %d\n", locked->value);

    cudaFree(out);
    slot->~SharedPayload();
    cu_managed::host::deallocate(slot);
  }
  cu_managed::host::destroyHeap();
  return 0;
}
