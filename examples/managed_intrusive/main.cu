// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Intrusive managed ownership. The payload derives from managed_ref_counted,
// so its refcount is part of the managed object.

#include <cu_managed/host.hpp>
#include <cu_managed/memory>

#include <cuda_runtime.h>

#include <cstdio>

struct Node : cu_managed::managed_ref_counted<Node>
{
  __host__ __device__ explicit Node(int initial) : value(initial) {}
  __host__ __device__ ~Node() {}
  int value;
};

__global__ void readNode(Node* node, int* out)
{
  out[0] = node->value;
}

__global__ void createAndDropNode(int* out)
{
  auto node = cu_managed::make_managed_intrusive<Node>(43);
  out[0] = node->value;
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
    auto node = cu_managed::make_managed_intrusive<Node>(37);
    auto copy = node;

    int* read = nullptr;
    int* created = nullptr;
    if(cudaMallocManaged(reinterpret_cast<void**>(&read), sizeof(int)) !=
           cudaSuccess ||
       cudaMallocManaged(reinterpret_cast<void**>(&created), sizeof(int)) !=
           cudaSuccess)
      return 1;

    readNode<<<1, 1>>>(node.get(), read);
    createAndDropNode<<<1, 1>>>(created);
    if(cudaDeviceSynchronize() != cudaSuccess)
      return 1;

    std::printf("intrusive value: %d\n", *read);
    std::printf("device-created intrusive value: %d\n", *created);
    cudaFree(read);
    cudaFree(created);
  }
  cu_managed::host::destroyHeap();
  return 0;
}
