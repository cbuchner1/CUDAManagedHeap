# Managed Objects

`<cu_managed/object.cuh>` provides a base class for objects that should use the
global managed heap through inherited class-specific allocation functions:

```cpp
#include <cu_managed/object.cuh>

class Matrix : public cu_managed::Object
{
public:
    __host__ __device__ Matrix(int rows, int cols);
    __host__ __device__ ~Matrix();
};

cu_managed::initHeap();
Matrix* matrix = new Matrix(64, 64);  // host or device code
delete matrix;
```

For a target that compiles device code using `object.cuh`, use:

```cmake
cu_managed_object(my_app)
```

The helper enables RDC/device linking and the Clang offload tool check. The
`Object` base does not install global device `new`/`delete`; only derived
class-specific allocation is redirected. Host and device allocation,
cross-deletion, scalar `new`/`delete`, and `new[]`/`delete[]` are supported.
`initHeap()` must run before either host or device construction.

`Object` has a protected, non-virtual destructor, so objects must be deleted
through their concrete type; deleting through an `Object*` is intentionally
rejected. A derived destructor must be accessible (the example declares a
public one). Allocation alignment follows the configured heap alignment
(`CMH_DATA_ALIGNMENT`, default 16 bytes).

For host-side temporary objects, `make_managed()` constructs the object in the
global managed heap and returns an owning `std::unique_ptr`:

```cpp
auto matrix = cu_managed::make_managed<Matrix>(64, 64);
kernel<<<1, 1>>>(matrix.get());
cudaDeviceSynchronize();  // matrix must outlive the kernel
```

`make_managed()` is host-only and requires `initHeap()`.

## Requirements for host/device classes

- Include `<cu_managed/object.cuh>` in every translation unit that allocates or
  deletes the class.
- Declare constructors, the destructor, and device-visible member functions with
  `__host__ __device__` when they are used from both sides.
- Make the concrete destructor public. `cu_managed::Object` has a protected,
  non-virtual destructor so deletion through `Object*` is rejected.
- Device-side allocation requires RDC/device linking. Use
  `cu_managed_object(my_target)` or configure `CUDA_SEPARABLE_COMPILATION`
  manually and perform the final device link.
- All translation units must use the same `CMH_NEWDELETE_HEAPARGS`,
  `CMH_DATA_ALIGNMENT`, and `CMH_MIN_CHUNK_SIZE` values.
- Keep the object layout device-compatible. Host-only members such as
  `std::string`, host pointers, host locks, and host-only virtual behavior are
  not usable from device code.
- Alignments above the configured `CMH_DATA_ALIGNMENT` are not supported by the
  inherited allocation operators.
- Call `cu_managed::initHeap()` before constructing objects on either host or
  device.
- Clang's cross-translation-unit `<<<>>>` launch limitation remains separate
  from the object allocation mechanism; use the existing launch-wrapper
  workaround where needed.

`make_managed()` is host-only and cannot replace device-side `new`.

## Virtual functions and vtables

CUDA maintains separate host and device vtables. A virtual pointer installed by
a host constructor points to host function addresses and is not valid for
virtual dispatch in device code. The reverse is also true for an object
constructed on the device.

Consequences:

- A CPU-constructed object passed to a kernel must not be used for virtual
  dispatch on the GPU.
- A device-constructed polymorphic object must not be used for virtual dispatch
  on the CPU.
- CUDA also disallows passing an object of a class with virtual functions by
  value as an argument to a `__global__` function.
- `make_managed()` constructs on the host, so it cannot be used to create an
  object that is intended to perform virtual calls on the device.

For objects that cross the host/device boundary, prefer non-virtual
`__host__ __device__` methods, CRTP/static dispatch, or separate host and device
implementations. Keep polymorphic objects entirely within one execution space.

See the CUDA Programming Guide's
[Virtual Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#virtual-functions)
section for the toolchain rules.

A dedicated helper example is
[`examples/cudamanagedheap_make_managed.cu`](../examples/cudamanagedheap_make_managed.cu):

```sh
cmake --build --preset nvcc --target cudamanagedheap_make_managed
./build/nvcc/cudamanagedheap_make_managed

cmake --build --preset clang --target cudamanagedheap_make_managed
./build/clang/cudamanagedheap_make_managed
```

The complete inheritance example is
[`examples/cudamanagedheap_object.cu`](../examples/cudamanagedheap_object.cu):

```sh
cmake --build --preset nvcc --target cudamanagedheap_object
./build/nvcc/cudamanagedheap_object

cmake --build --preset clang --target cudamanagedheap_object
./build/clang/cudamanagedheap_object
```

---

[Back to README](../README.md)
