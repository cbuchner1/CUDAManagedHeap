# Managed smart pointers

These are standard-library-style smart pointers with a control block (or
intrusive counter) in managed memory. They are distinct from `std::shared_ptr`
and `std::unique_ptr`; use the `cu_managed::host_unique_ptr`,
`cu_managed::device_unique_ptr`, `cu_managed::device_shared_ptr`,
`cu_managed::device_intrusive_ptr`, and `cu_managed::managed_*` names.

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

## Array shared ownership

```cpp
auto values = cu_managed::make_managed_shared<int[]>(count);
values[0] = 7;
auto copy = values;
cu_managed::managed_weak_ptr<int[]> weak = values;
```

`managed_shared_ptr<T[]>` and `managed_weak_ptr<T[]>` are the array
specializations. `make_managed_shared<T[]>(count)` default-constructs the
elements and manages their lifetime through the same host/device shared
control-block mechanism. Elements are accessed with `operator[]` and `size()`.

Only unbounded array types are supported. `make_managed_shared<int[3]>(3)` is
rejected at compile time; use an unbounded array with a runtime count. Use
`managed_raw_array<T>` from [Memory utilities](memory-utilities.md) when the
storage must remain uninitialized for container construction.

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

## Device-only shared pointers

```cpp
__global__ void worker(int* out)
{
  auto first = cu_managed::make_device_shared<Payload>(42);
  auto second = first;
  out[0] = second->value;
}
```

`device_shared_ptr<T>` is device-only and uses device-scope `atomicAdd` /
`atomicSub` operations rather than system-scope atomics. It is intended for
objects whose ownership and control-block access remain entirely on one
device. The host must not retain, release, or inspect the control block.

The object and control block are still allocated from the managed heap, so
their addresses are UVA-accessible, but the host must treat them as
device-owned.

`device_weak_ptr<T>` provides device-only weak observation and has the same
`lock()` / `expired()` / `use_count()` semantics as `managed_weak_ptr`:

```cpp
auto weak = first.weak();
if(auto locked = weak.lock())
  use(locked->value);
```

The weak count is also updated with device-scope atomics; host code must not
inspect either count.

## Device-only intrusive pointers

For device-only types that already use intrusive reference counting:

```cpp
struct Node : cu_managed::device_ref_counted<Node>
{
  __device__ Node(int v) : value(v) {}
  __device__ ~Node() {}
  int value;
};

__global__ void worker(int* out)
{
  auto node = cu_managed::make_device_intrusive<Node>(7);
  out[0] = node->value;
}
```

`device_ref_counted<Derived>` puts the count in the object and uses device-scope
atomics. `device_intrusive_ptr<T>` stores only the object pointer and has no
weak-pointer variant. The object must be device-allocated and device-deletable;
the host must not access it or its count. Use `device_shared_ptr` instead when
weak observation or a separate control block is required.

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

## Choosing a pointer

| Need | Type | Reference counting | Use when |
|---|---|---|---|
| Host owns, device only uses | `host_unique_ptr<T>` | none | The host controls lifetime; the device uses `get()`. |
| Device owns locally | `device_unique_ptr<T>` | none | The object is created, used, and destroyed in device code. |
| Shared, device only | `device_shared_ptr<T>` / `device_weak_ptr<T>` | device-scope atomics | Every owner and every control-block access is on one device; the host is excluded. |
| Shared, device only, intrusive | `device_intrusive_ptr<T>` | device-scope atomics | The type already derives from `device_ref_counted`; the host is excluded. |
| Shared across host and device | `managed_shared_ptr<T>` / `managed_weak_ptr<T>` | system-scope atomics | Host and device may independently retain/release the same object. |
| Shared across host and device, intrusive | `managed_intrusive_ptr<T>` | system-scope atomics | The type already derives from `managed_ref_counted`. |

Use unique ownership whenever possible. It avoids reference-count atomics
entirely and makes ownership explicit. Use `device_shared_ptr` or
`device_intrusive_ptr` only when the host truly never touches the control block;
use `managed_shared_ptr` or `managed_intrusive_ptr` whenever host and device
ownership can overlap. There is no supported ownership handoff between host and
device unique pointers.

## Performance notes

Every strong copy performs one atomic increment and every destruction performs
one atomic decrement. `weak_ptr::lock()` is more expensive because it also
updates the weak count and performs a compare/exchange on the strong count.
`use_count()` is a diagnostic operation and performs an atomic load; avoid it in
hot loops.

`device_shared_ptr` can be faster than `managed_shared_ptr` because device-scope
atomics do not need the system coherence/fence path. The benefit depends heavily
on contention. A microbenchmark on a TITAN V (CUDA 12.9, 80 blocks × 256
threads, 20,000 iterations per thread, best of five) measured the following
retain/release-pair throughput, with the host inactive and both pointer types
created on the device:

| Access pattern | Objects | `managed_shared_ptr` | `device_shared_ptr` | Relative |
|---|---:|---:|---:|---:|
| One pointer shared by all threads | 1 | 536.9 Mpair/s | 538.7 Mpair/s | 1.00× |
| One pointer per block, 256 threads each | 80 | 1220.9 Mpair/s | 2383.1 Mpair/s | 1.95× |
| One pointer per thread | 20,480 | 23,296 Mpair/s | 20,527 Mpair/s | 0.88× |

A pair is one retain plus one release, i.e. two atomic operations. These
numbers are a single-device observation, not a portability guarantee. The main
conclusions are:

- A single hot shared pointer is limited by contention on one counter; device
  scope does not help there.
- Under moderate contention, device-scope atomics showed about a 2× throughput
  benefit.
- With many independent objects and no contention, atomic scope was not the
  dominant cost; the measurement did not show a device-scope win.

For high-frequency device work, acquire a shared pointer once at the kernel or
scope boundary and use a raw pointer inside the loop. Avoid `weak_ptr::lock()`,
`use_count()`, and repeated shared-pointer copies in hot loops; prefer
`host_unique_ptr` or `device_unique_ptr` when shared ownership is not actually
required.

## Examples

- [`examples/host_unique/main.cu`](../examples/host_unique/main.cu) — host-owned
  unique pointer used by a kernel.
- [`examples/device_unique/main.cu`](../examples/device_unique/main.cu) —
  device-local unique ownership.
- [`examples/managed_shared/main.cu`](../examples/managed_shared/main.cu) —
  shared and weak pointers with host/device reference counting.
- [`examples/device_shared/main.cu`](../examples/device_shared/main.cu) —
  device-only shared ownership with device-scope atomics.
- [`examples/device_intrusive/main.cu`](../examples/device_intrusive/main.cu) —
  device-only intrusive ownership with device-scope atomics.
- [`examples/managed_intrusive/main.cu`](../examples/managed_intrusive/main.cu) —
  intrusive ownership on host and device.

## Requirements and limits

- The global managed heap must be initialized and must outlive the pointer.
- Shared and intrusive objects that may be destroyed on the device need a
  `__host__ __device__` destructor that is safe on the device.
- `device_ref_counted` and `device_intrusive_ptr` objects must be device-created
  and device-destroyed; they have no host or weak-pointer interface.
- The payload itself still needs synchronization; only the reference count is
  thread-safe.
- A smart-pointer **object** must not be mutated concurrently: do not reset,
  assign, or move the same object while another thread copies it. Concurrent
  read-only copies of the same pointer object are safe. Separate copies may also
  be retained/released concurrently, including across host and device.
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

The public header is `<cu_managed/memory>`. The CUDA-aware implementation
details live under `cu_managed::detail` and `include/cu_managed/detail/`; they
are installed because the templates require their definitions, but they are not
part of the supported API surface.

`<cu_managed/managed_ptr.cuh>` is retained as a deprecated forwarding header for
0.5.x/0.6.x compatibility and will be removed in 0.7.0.

The host unique-pointer API is available in plain C++ code; device unique
pointers and device-only shared/intrusive ownership are intended for translation
units compiled with the CUDA toolchain.
