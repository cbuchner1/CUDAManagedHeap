# Managed Objects

`<cu_managed/object.cuh>` provides a base class for objects that should use the
global managed heap through inherited class-specific allocation functions:

```cpp
#include <cu_managed/object.cuh>

class Matrix : public cu_managed::HostFallbackObject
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
cu_managed_enable_managed_objects(my_app)
```

The helper enables RDC/device linking and the Clang offload tool check. The
`Object` base does not install global device `new`/`delete`; only derived
class-specific allocation is redirected. Host and device allocation,
cross-deletion, scalar `new`/`delete`, and `new[]`/`delete[]` are supported.
`initHeap()` or a `heap_scope` must run before either host or device construction.

`Object` has a protected, non-virtual destructor, so objects must be deleted
through their concrete type; deleting through an `Object*` is intentionally
rejected. A derived destructor must be accessible (the example declares a
public one). Allocation alignment follows the configured heap alignment
(`cu_managed::heap_config::dataAlignment`, 16 bytes by default). Host fallback
uses aligned host allocation for over-aligned types; an active heap rejects an
over-aligned request rather than returning under-aligned storage.

The allocation policy is selectable with
`cu_managed::BasicObject<allocation_fallback>`: `HostFallbackObject` is the
explicit managed-or-host policy, `ManagedObject` requires the managed heap,
and `HostOnlyObject` always uses host storage. `Object` remains the
compatibility spelling; library code should name `HostFallbackObject`,
`ManagedObject`, or `HostOnlyObject` explicitly. The CPU-only `cu_managed_host`
package also provides `HostFallbackObject` and defines `Object` as a host-only
object.

For host-side temporary objects, `make_host_unique<T>()` constructs the
object in the global managed heap and returns an owning `std::unique_ptr`:

```cpp
auto matrix = cu_managed::make_host_unique<Matrix>(64, 64);
kernel<<<1, 1>>>(matrix.get());
cudaDeviceSynchronize();  // matrix must outlive the kernel
```

`make_host_unique()` is host-only and requires an active global heap. It always uses the
process-wide global managed heap. For an explicitly owned local heap, use
`make_host_unique_on(heap, args...)`, which returns a `unique_ptr` whose deleter returns the
object to that heap instance. `make_host_unique_on()` and the local heap type require a CUDA
translation unit; plain C++ code should use the global `cu_managed::host` API
instead.

Class-specific `operator new`/`delete` apply only to allocation of the object
itself. A `new OtherType` inside a member function uses `OtherType`'s allocator
(or the global allocation function); `Object`'s operators do not propagate to
member allocations.

## Requirements for host/device classes

- Include `<cu_managed/object.cuh>` in every translation unit that allocates or
  deletes the class.
- Declare constructors, the destructor, and device-visible member functions with
  `__host__ __device__` when they are used from both sides.
- Make the concrete destructor public. `cu_managed::Object` has a protected,
  non-virtual destructor so deletion through `Object*` is rejected.
- Device-side allocation requires RDC/device linking. Use
  `cu_managed_enable_managed_objects(my_target)` or configure
  `CUDA_SEPARABLE_COMPILATION` manually and perform the final device link.
- All translation units must see the same generated `cu_managed::heap_config`.
- Keep the object layout device-compatible. Host-only members such as
  `std::string`, host pointers, host locks, and host-only virtual behavior are
  not usable from device code.
- Alignments above `cu_managed::heap_config::dataAlignment` are supported only
  while the managed heap is inactive (host fallback); an active heap rejects
  them. Use `HostFallbackObject`, `ManagedObject`, or `HostOnlyObject` to make
  the fallback policy explicit.
- Call `cu_managed::initHeap()` before constructing objects on either host or
  device.
- Clang's cross-translation-unit `<<<>>>` launch limitation remains separate
  from the object allocation mechanism; use the existing launch-wrapper
  workaround where needed.

`make_host_unique()` is host-only and cannot replace device-side `new`.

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
- `make_host_unique()` constructs on the host, so it cannot be used to create an
  object that is intended to perform virtual calls on the device.

For objects that cross the host/device boundary, prefer non-virtual
`__host__ __device__` methods, CRTP/static dispatch, or separate host and device
implementations. Keep polymorphic objects entirely within one execution space.

See the CUDA Programming Guide's
[Virtual Functions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)
section for the toolchain rules.

A dedicated helper example is
[`examples/host_unique/main.cu`](../examples/host_unique/main.cu):

```sh
cmake --build --preset nvcc --target cudamanagedheap_host_unique
./build/nvcc/cudamanagedheap_host_unique

cmake --build --preset clang --target cudamanagedheap_host_unique
./build/clang/cudamanagedheap_host_unique
```

The complete inheritance example is
[`examples/integration/main.cu`](../examples/integration/main.cu), which derives
`TestVector` from `Object` and uses it from host and device code.

---

[Back to README](https://github.com/cbuchner1/CUDAManagedHeap/blob/master/README.md)
