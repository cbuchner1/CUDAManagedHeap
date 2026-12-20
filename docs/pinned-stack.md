# Pinned-Stack Threads and `cu_managed_main`

`<cu_managed/pinned_thread.cuh>` (application runtime target) provides an
experimental way to run a pthread
with its stack in page-locked, CUDA-mapped host memory. This allows ordinary
automatic function-local objects on that stack to be accessed by a GPU kernel
through zero-copy mapped memory.

## API

```cpp
std::size_t cu_managed::parent_stack_size();
int cu_managed::run_on_pinned_stack(
    int (*entry)(int, char**),
    int argc,
    char** argv,
    std::size_t stack_size = 0);
```

- `parent_stack_size()` queries the calling pthread's stack size on Linux.
- `run_on_pinned_stack()` allocates a pinned mapped stack, creates one pthread,
  runs `entry`, joins it, synchronizes CUDA, and frees the stack.
- If `stack_size` is zero, the parent thread's stack size is used.
- The worker inherits the main thread's CUDA device selection.

Under Unified Virtual Addressing (UVA), a mapped pinned host pointer is also a
valid device pointer, and `cudaHostGetDevicePointer()` returns the same address.
In that case the stack-local address can be passed directly:

```cpp
kernel<<<1, 1>>>(&local);
```

### Systems without UVA

`pinned_device_pointer()` is required when Unified Virtual Addressing is not
available. In that case the host and device mappings of the pinned stack can
have different numeric addresses, so `&local` must not be passed directly to a
kernel. Note that CUDA Unified Memory itself depends on UVA, so a program that
successfully initialized the managed heap can pass pinned-stack addresses
directly; the helper matters for pinned-stack-only code that does not use
managed memory (for example a pinned-stack-only program without a heap).

Translate the stack-local address inside the pinned worker:

```cpp
int device = 0;
cudaDeviceProp properties{};
cudaGetDevice(&device);
cudaGetDeviceProperties(&properties, device);

PinnedObject local(21);
PinnedObject* device_local = &local;
if(!properties.unifiedAddressing)
    device_local = cu_managed::pinned_device_pointer(&local);

kernel<<<1, 1>>>(device_local);
```

The translation is valid only inside the pinned worker, only for pointers
inside that worker's stack, and only for the lifetime of the worker.

## `cu_managed_main`

Include `<cu_managed/main.cuh>` (application runtime target) in exactly one
translation unit and define the macro before the include:

```cpp
#define CU_MANAGED_MAIN
#include <cu_managed/main.cuh>

int cu_managed_main(int argc, char** argv)
{
    // Runs on the pinned worker stack.
    return 0;
}
```

The header supplies the real `main()`, calls `cu_managed_main()` on the pinned
worker, and returns its integer result to the process.

`cu_managed_main` deliberately does **not** own the managed heap. Compose heap
lifetime and the pinned worker explicitly:

```cpp
int main(int argc, char** argv)
{
    cu_managed::heap_scope heap(8U * 1024U * 1024U, 512U * 1024U * 1024U);
    return cu_managed::run_on_pinned_stack(cu_managed_main, argc, argv);
}
```

This makes the failure mode explicit: `heap_scope` throws if no managed-memory
device is available instead of continuing with a null heap. A program that only
needs the pinned stack can omit the scope.

Heap initialization uses `cudaMemcpyToSymbol`, so `main()` must be in a CUDA
translation unit. The `cu_managed_main` definition itself may live in the same
translation unit or another linked one; exactly one translation unit must
define it.

The `cu_managed_main` definition itself may live in the same translation unit or
another linked one; exactly one translation unit must define it.

## Local `Object` example

```cpp
class PinnedObject : public cu_managed::Object
{
public:
    __host__ __device__ explicit PinnedObject(int value) : value(value) {}
    __host__ __device__ ~PinnedObject() {}

    __host__ __device__ int doubled() const { return value * 2; }

    int value;
};

__global__ void process(PinnedObject* object)
{
    object->value = object->doubled();
}

int cu_managed_main(int, char**)
{
    PinnedObject local(21);

    process<<<1, 1>>>(cu_managed::pinned_device_pointer(&local));
    if(cudaDeviceSynchronize() != cudaSuccess || local.value != 42)
        return 1;

    return 0;
}
```

The complete example is
[`examples/managed_main/main.cu`](../examples/managed_main/main.cu), which uses a
pinned-stack `TestVector` as kernel input and a pinned-stack output pointer.

## Restrictions

- **Zero-copy is slow.** The GPU accesses the stack over PCIe/NVLink, not from
  local device memory. Reads and writes can have much higher latency and lower
  bandwidth than managed or device memory access.
- **This is not Unified Memory.** The stack cannot migrate to the device.
- **Page locking is expensive.** A parent-thread-sized stack may pin several
  megabytes of host memory. Pinning can fail or consume a limited resource.
- **No guard page.** The helper sets the pthread guard size to zero. Stack
  overflow is not caught by a guard page.
- **Synchronize before locals die.** The worker must wait for any kernel that
  uses stack-local objects before returning; the helper's final synchronization
  happens after the worker stack frame has already ended.
- **No concurrent host mutation.** The CPU must not modify objects on the stack
  while a kernel is reading or writing them.
- **No virtual dispatch across the boundary.** The usual CUDA vtable restrictions
  apply. See [Managed Objects](managed-objects.md).
- **Device-compatible layout required.** Host-only members, host pointers, and
  host-only synchronization are not usable from device code.
- **Linux/pthreads only.** The implementation depends on
  `pthread_getattr_np` and `pthread_attr_setstack`.
- **Device mapping support required.** `canMapHostMemory` must be true and
  `cudaHostGetDevicePointer` must succeed.
- **Direct stack pointers require UVA.** Without Unified Virtual Addressing,
  use `pinned_device_pointer()`; the host and device addresses may differ.
- **Device selection must be compatible.** The helper propagates the current
  device from the parent to the worker, but all participating code must use the
  same device.
- **No deep or recursive GPU stack use.** Zero-copy stack accesses are a poor
  fit for stack-heavy device code.

For ordinary host/device data sharing, use `cu_managed::make_host_unique()` or an
explicit managed frame instead.

---

[Back to README](https://github.com/cbuchner1/CUDAManagedHeap/blob/master/README.md)
