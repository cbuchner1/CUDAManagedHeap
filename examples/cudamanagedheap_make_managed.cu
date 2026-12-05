#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <cstdio>

struct ManagedVector
{
  float x;
  float y;
};

__global__ void scaleManagedVector(ManagedVector* vector, float factor)
{
  vector->x *= factor;
  vector->y *= factor;
}

int main()
{
  cu_managed::initHeap();

  {
    // Construct a function-local object in managed memory. The unique_ptr
    // keeps it alive until the kernel has finished.
    auto vector = cu_managed::make_managed<ManagedVector>();
    vector->x = 1.5f;
    vector->y = 2.5f;

    scaleManagedVector<<<1, 1>>>(vector.get(), 2.0f);
    const cudaError_t error = cudaDeviceSynchronize();
    if(error != cudaSuccess || vector->x != 3.0f || vector->y != 5.0f)
    {
      std::fprintf(stderr, "managed vector failed: %s\n",
                   cudaGetErrorString(error));
      return 1;
    }
  }

  cu_managed::destroyHeap();
  std::printf("cudamanagedheap_make_managed: success\n");
  return 0;
}
