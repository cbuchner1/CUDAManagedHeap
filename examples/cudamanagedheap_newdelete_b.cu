#include "examples/cudamanagedheap_newdelete.cuh"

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

void launchAllocateArray(int** out)
{
  void* args[] = {&out};
  CUDA_CHECKED_CALL(cudaLaunchKernel(
      reinterpret_cast<void*>(allocateArrayKernel), dim3(1), dim3(1),
      args, 0, nullptr));
}

void launchNewDelete(int* out)
{
  void* args[] = {&out};
  CUDA_CHECKED_CALL(cudaLaunchKernel(
      reinterpret_cast<void*>(newDeleteKernel), dim3(1), dim3(1),
      args, 0, nullptr));
}
