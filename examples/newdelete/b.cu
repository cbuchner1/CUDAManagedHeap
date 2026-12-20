// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/heap.cuh>

#include <cu_managed/launch.cuh>

__global__ void allocateArrayKernel(int** out)
{
  int* values = new int[8];
  for (int i = 0; i < 8; ++i)
    values[i] = i * 7;
  *out = values;
}

__global__ void newDeleteKernel(int* out)
{
  int* values = new int[8];
  for (int i = 0; i < 8; ++i)
    values[i] = i + 1;
  int sum = 0;
  for (int i = 0; i < 8; ++i)
    sum += values[i];
  delete[] values;
  *out = sum;
}

__global__ void deleteArrayKernel(int* values)
{
  delete[] values;
}

// Defined next to their kernels; see launchAllocateInt in the sibling file.
void launchAllocateArray(int** out)
{
  cu_managed::launchKernel(allocateArrayKernel, dim3(1), dim3(1), out);
}

void launchNewDelete(int* out)
{
  cu_managed::launchKernel(newDeleteKernel, dim3(1), dim3(1), out);
}

void launchDeleteArray(int* values)
{
  cu_managed::launchKernel(deleteArrayKernel, dim3(1), dim3(1), values);
}
