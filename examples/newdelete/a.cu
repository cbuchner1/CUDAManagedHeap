// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/heap.cuh>

#include <cu_managed/launch.cuh>

__global__ void allocateIntKernel(int** out)
{
  *out = new int(123);
}

// Defined next to the kernel, which is what makes the launch work with clang's
// device linking; the actual launch is a single line.
void launchAllocateInt(int** out)
{
  cu_managed::launchKernel(allocateIntKernel, dim3(1), dim3(1), out);
}
