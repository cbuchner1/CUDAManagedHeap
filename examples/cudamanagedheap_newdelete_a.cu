#include "examples/cudamanagedheap_newdelete.cuh"

__global__ void allocateIntKernel(int** out)
{
  *out = new int(123);
}

void launchAllocateInt(int** out)
{
  void* args[] = {&out};
  CUDA_CHECKED_CALL(cudaLaunchKernel(
      reinterpret_cast<void*>(allocateIntKernel), dim3(1), dim3(1),
      args, 0, nullptr));
}
