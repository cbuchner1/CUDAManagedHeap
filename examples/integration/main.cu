// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

// Integration example: one global managed heap, device new/delete redirected
// by <cu_managed/heap.cuh>, and an explicitly composed heap_scope plus
// run_on_pinned_stack worker. The container derives from cu_managed::Object.

#include <cu_managed/global_heap.cuh>
#include <cu_managed/pinned_thread.cuh>

#include <cu_managed/heap.cuh>
#include <cu_managed/object.cuh>

#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <cstring>
#include <initializer_list>

// Deriving from cu_managed::Object provides the class-specific new/delete on
// host and device. No operator new/delete boilerplate is needed here.
template<typename T>
class TestVector : public cu_managed::Object
{
public:
  __host__ __device__ TestVector(const std::initializer_list<T>& inputs)
  {
    _size = inputs.size();
    _data = cu_managed::allocate_array<T>(_size);
    T* target = _data;
    for(auto value : inputs)
      *target++ = value;
  }

  __host__ __device__ TestVector(const TestVector& rhs)
  {
    _size = rhs._size;
    _data = cu_managed::allocate_array<T>(_size);
    memcpy(_data, rhs._data, _size * sizeof(T));
  }

  __host__ __device__ TestVector& operator=(const TestVector&) = delete;

  __host__ __device__ ~TestVector()
  {
    cu_managed::deallocate_array(_data);
  }

  __host__ __device__ std::size_t size() const { return _size; }
  __host__ __device__ const T& operator[](std::size_t index) const { return _data[index]; }

  __host__ __device__ void print(const char* name) const
  {
    printf("%s (%zu):", name, _size);
    for(std::size_t i = 0; i < _size; ++i)
      printf(" %d", static_cast<int>(_data[i]));
    printf("\n");
  }

private:
  std::size_t _size = 0;
  T* _data = nullptr;
};

__global__ void createVectorOnGPU(const TestVector<int>* input,
                                  TestVector<int>** output_p)
{
  // Read the input from the pinned worker stack (zero-copy) and create the
  // output object in the global device heap through Object::operator new.
  *output_p = new TestVector<int>({(*input)[0] + 3,
                                   (*input)[1] + 3,
                                   (*input)[2] + 3});
}

int example_main(int, char**)
{
  // main.cuh initialized the heap before calling us. A null cu_managed::detail::hostHeap means
  // there is no usable CUDA device with managed memory/UVA.
  if(cu_managed::detail::hostHeap == nullptr)
  {
    std::printf("This example requires a CUDA device with managed memory/UVA.\n");
    return 0;
  }

  // input and output live on the pinned worker stack. Managed memory requires
  // UVA, so their host addresses are also their device addresses and can be
  // passed directly. A plain host stack outside the pinned worker would still
  // NOT be device-accessible.
  TestVector<int> input({1, 2, 3});
  input.print("input (host)");

  TestVector<int>* output = nullptr;
  createVectorOnGPU<<<1, 1>>>(&input, &output);
  if(cudaDeviceSynchronize() != cudaSuccess)
  {
    std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 1;
  }

  output->print("output (host)");

  // Object's class-specific delete returns the object to the global heap.
  delete output;

  return 0;
}

int main(int argc, char** argv)
{
  try
  {
    // Heap ownership and the pinned worker are composed explicitly.
    [[maybe_unused]] cu_managed::heap_scope heap(
        8U * 1024U * 1024U, 512U * 1024U * 1024U);
    return cu_managed::run_on_pinned_stack(example_main, argc, argv);
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "cudamanagedheap_integration failed: %s\n",
                 error.what());
    return 1;
  }
}
