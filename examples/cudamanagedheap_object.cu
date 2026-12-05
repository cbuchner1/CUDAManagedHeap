#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <cstdio>

class ManagedInt : public cu_managed::Object
{
public:
  __host__ __device__ explicit ManagedInt(int initial) : value(initial) {}
  __host__ __device__ ~ManagedInt() {}

  int value;
};

__global__ void createManagedInt(ManagedInt** out, int value)
{
  *out = new ManagedInt(value);
}

__global__ void setManagedInt(ManagedInt* object, int value)
{
  object->value = value;
}

int main()
{
  cudaError_t error = cudaSuccess;
  cu_managed::initHeap();

  ManagedInt* host_object = new ManagedInt(11);
  setManagedInt<<<1, 1>>>(host_object, 21);
  error = cudaDeviceSynchronize();
  if(error != cudaSuccess || host_object->value != 21)
  {
    std::fprintf(stderr, "host object failed: %s\n", cudaGetErrorString(error));
    return 1;
  }

  ManagedInt** device_slot = nullptr;
  error = cudaMallocManaged(reinterpret_cast<void**>(&device_slot), sizeof(*device_slot));
  if(error != cudaSuccess)
  {
    std::fprintf(stderr, "device slot allocation failed: %s\n", cudaGetErrorString(error));
    return 1;
  }
  *device_slot = nullptr;

  createManagedInt<<<1, 1>>>(device_slot, 31);
  error = cudaDeviceSynchronize();
  if(error != cudaSuccess || *device_slot == nullptr || (*device_slot)->value != 31)
  {
    std::fprintf(stderr, "device object failed: %s\n", cudaGetErrorString(error));
    cudaFree(device_slot);
    return 1;
  }

  ManagedInt* device_object = *device_slot;
  setManagedInt<<<1, 1>>>(device_object, 41);
  error = cudaDeviceSynchronize();
  if(error != cudaSuccess || device_object->value != 41)
  {
    std::fprintf(stderr, "device object update failed: %s\n", cudaGetErrorString(error));
    cudaFree(device_slot);
    return 1;
  }

  delete device_object;
  delete host_object;
  cudaFree(device_slot);
  cu_managed::destroyHeap();

  std::printf("cudamanagedheap_object: success\n");
  return 0;
}
