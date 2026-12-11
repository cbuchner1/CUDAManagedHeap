#define CU_MANAGED_MAIN
#include <cu_managed/main.cuh>
#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <cstdio>

class PinnedObject : public cu_managed::Object
{
public:
  __host__ __device__ explicit PinnedObject(int initial) : value(initial) {}
  __host__ __device__ ~PinnedObject() {}

  __host__ __device__ int doubled() const
  {
    return value * 2;
  }

  int value;
};

__global__ void processPinnedObject(PinnedObject* object)
{
  object->value = object->doubled();
}

int cu_managed_main(int argc, char** argv)
{
  if(argc > 1)
    std::printf("cu_managed_main argument: %s\n", argv[1]);

  // Under Unified Virtual Addressing, a mapped pinned host pointer is also a
  // valid device pointer, so the stack-local address can be used directly.
  int device = 0;
  cudaDeviceProp properties{};
  if(cudaGetDevice(&device) != cudaSuccess ||
     cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
     !properties.unifiedAddressing)
  {
    std::fprintf(stderr, "pinned object example requires UVA\n");
    return 1;
  }

  // Without UVA, host and device aliases of this pinned stack may differ.
  // Such systems must pass cu_managed::pinned_device_pointer(&local) instead
  // of &local; see docs/pinned-stack.md.

  // This object is a normal C++ automatic local. Its storage is on the
  // worker's page-locked, CUDA-mapped stack.
  PinnedObject local(21);

  processPinnedObject<<<1, 1>>>(&local);
  const cudaError_t error = cudaDeviceSynchronize();
  if(error != cudaSuccess || local.value != 42)
  {
    std::fprintf(stderr, "pinned object processing failed: %s\n",
                 cudaGetErrorString(error));
    return 1;
  }

  std::printf("pinned object result: %d\n", local.value);
  return 0;
}
