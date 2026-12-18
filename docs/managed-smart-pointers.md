# Managed smart pointers

These are standard-library-style smart pointers with a control block (or
intrusive counter) in managed memory. They are distinct from `std::shared_ptr`
and `std::unique_ptr`; use the `cu_managed::host_unique_ptr`,
`cu_managed::device_unique_ptr`, and `cu_managed::managed_*` names.

## Shared ownership

```cpp
struct Payload
{
  __host__ __device__ Payload(int v) : value(v) {}
  __host__ __device__ ~Payload() {}
  int value;
};

auto object = cu_managed::make_managed_shared<Payload>(42);
cu_managed::managed_shared_ptr<Payload> copy = object;
```

The object and its control block are allocated together in managed memory. The
reference count uses system-scope atomics, so host and device copies can be
released concurrently.

```cpp
cu_managed::managed_weak_ptr<Payload> weak = object;
if(auto locked = weak.lock())
  use(locked.get());
```

`managed_weak_ptr` keeps the control block alive without keeping the payload
alive. `lock()` promotes it only if the strong count is still nonzero.

## Intrusive ownership

For objects that already participate in reference counting:

```cpp
struct Node : cu_managed::managed_ref_counted<Node>
{
  __host__ __device__ Node(int v) : value(v) {}
  __host__ __device__ ~Node() {}
  int value;
};

auto node = cu_managed::make_managed_intrusive<Node>(7);
```

`managed_ref_counted<Derived>` supplies the atomic refcount and derives from
`cu_managed::Object`, so allocation uses the managed `new`/`delete` path. The
intrusive pointer stores only the object pointer and requires no separate
control block.

## Host-owned unique pointers

```cpp
auto object = cu_managed::make_host_unique<Payload>(42);
```

`host_unique_ptr<T>` is a host-only `std::unique_ptr` whose deleter returns
the object to the managed heap. The device may use `object.get()`, but it does
not own or delete the object. `make_host_unique_on(heap, ...)` targets a local
heap and returns `host_unique_ptr_on<T, Heap>`.

## Device-local unique pointers

```cpp
__global__ void worker(int* out)
{
  auto object = cu_managed::make_device_unique<Payload>(42);
  out[0] = object->value;
}
```

`device_unique_ptr<T>` is move-only and device-only. It allocates the object
with `cu_managed::allocate`, destroys it with a device-callable destructor, and
deallocates it on the device. There is intentionally no host-side adoption or
cross-domain `release` bridge; use `managed_shared_ptr` when ownership must
span host and device.

## Examples

- [`examples/host_unique/main.cu`](../examples/host_unique/main.cu) — host-owned
  unique pointer used by a kernel.
- [`examples/device_unique/main.cu`](../examples/device_unique/main.cu) —
  device-local unique ownership.
- [`examples/managed_shared/main.cu`](../examples/managed_shared/main.cu) —
  shared and weak pointers with host/device reference counting.
- [`examples/managed_intrusive/main.cu`](../examples/managed_intrusive/main.cu) —
  intrusive ownership on host and device.

## Requirements and limits

- The global managed heap must be initialized and must outlive the pointer.
- Shared and intrusive objects that may be destroyed on the device need a
  `__host__ __device__` destructor that is safe on the device.
- The payload itself still needs synchronization; only the reference count is
  thread-safe.
- A smart-pointer **object** must not be copied/reset concurrently. Separate
  copies may be retained/released concurrently.
- Passing a smart pointer by value as a kernel argument should not be used as
  a way to transfer ownership: CUDA copies kernel arguments without necessarily
  running the C++ copy constructor/destructor semantics. Store the pointer in
  managed memory and copy it explicitly when device-side reference counting is
  required.
- Managed allocation alignment must satisfy `heap_config::dataAlignment`.

## CMake integration

These headers require the host implementation:

```cmake
cu_managed_configure(my_app)
cu_managed_enable_host_api(my_app)
```

The files are CUDA-aware `.cuh` headers. The host unique-pointer API is
available in plain C++ code; device unique pointers and shared/intrusive
ownership are intended for translation units compiled with the CUDA toolchain.
