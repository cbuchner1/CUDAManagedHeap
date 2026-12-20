# Error handling contract

CUDA device code has no standard C++ exception handling. That is a language and
execution-model constraint, not an implementation shortcut in this library.
The contract is therefore layered by failure semantics; it is not a promise of
host/device exception parity.

## Layers

| API | Host failure | Device failure | Recoverable? |
|---|---|---|---|
| `try_allocate` / `try_deallocate` | returns `nullptr` / no-op | returns `nullptr` / no-op | yes |
| `host::allocate` / `host::deallocate` | throws `std::bad_alloc` | n/a | host only |
| `device::allocate` / `device::deallocate` | n/a | traps | no (device) |
| `allocate` / `deallocate` | throws `std::bad_alloc` | traps | no (device) |
| `make_host_unique` / `make_host_unique_on` | throws `std::bad_alloc` or constructor exception | not available | host only |
| `new` / `delete` | host `new` throws `std::bad_alloc` | device `new` traps | no (device) |
| `ManagedHeap::alloc` / `dealloc` | raw primitive; `alloc` returns `nullptr` | raw primitive; `alloc` returns `nullptr` | caller checks |

`deallocate` and `delete` have no allocation-failure case. They are not a
recovery point.

## Portable non-throwing layer

Use these when the caller must handle allocation failure:

```cpp
void* block = cu_managed::try_allocate(bytes);
if(block == nullptr)
{
  // report, retry, or fall back
}
cu_managed::try_deallocate(block);
```

`try_allocate` and `try_deallocate` never throw and never trap. They return
`nullptr` when no heap is initialized, when the request exceeds the configured
single-allocation limit, or when the heap cannot satisfy it. `try_allocate(0)`
behaves like a one-byte allocation, matching the `new` convention.

No array construction helper is exposed for this layer: `try_allocate` returns
raw storage. Initializing an array of non-trivial objects requires the
throwing/trapping `allocate_array` or explicit construction.

## Throwing/trapping layer

Use these when failure is fatal for the operation:

```cpp
auto* object = cu_managed::allocate(bytes);          // host throws
auto  value  = cu_managed::make_host_unique<Foo>(args); // host-only, throws
auto* device = cu_managed::allocate_on(heap, bytes); // host throws/device traps
```

`make_host_unique` and `make_host_unique_on` are host-only because they
return a host `std::unique_ptr`. Device object construction uses `new`, which
traps on allocation failure.

On the host, using the global heap from a different CUDA device is a
`std::logic_error`; `try_allocate` returns `nullptr` in that case. On the host,
a constructor exception from `make_host_unique` propagates normally. On the
device, constructors cannot unwind; allocation failure in `new` traps.

## `new` and `delete`

Global device `new`/`delete` follow the same split:

```cpp
auto* p = new Foo(...);   // host: throws; device: traps on failure
delete p;
```

The replacement operators cannot make device `new` throw. A device allocation
failure either traps or returns null; the library chooses the trap because a
null return from `operator new` is not a recoverable C++ `new` failure.

## Host-only API

`cu_managed::host` and `cu_managed::device` make the domain explicit:

```cpp
cu_managed::host::try_allocate(bytes);  // non-throwing, nullptr
cu_managed::host::allocate(bytes);      // throws
cu_managed::host::make<T>(...);         // throws, host-only

cu_managed::device::try_allocate(bytes); // non-throwing, nullptr
cu_managed::device::allocate(bytes);     // traps
```

The unqualified `cu_managed::allocate` remains the source-compatible dispatch
form. `cu_managed::device` functions are `__device__`-only, so host code cannot
accidentally select the trapping behavior.

See [host.hpp](../include/cu_managed/host.hpp).

## Scope destructors

`heap_scope` and `device_heap_scope` are `noexcept` destructors. If their
cleanup fails (global heap destruction or device-heap restoration), they log
the error to `stderr` and call `std::terminate()`. They do not silently swallow
the failure. Use the explicit `destroyHeap()` when the caller wants an
exception instead.

## CUDA runtime error checks

The public `<cu_managed/cuda_error.cuh>` header exposes the host-side CUDA
runtime error helpers used by the allocator implementation:

```cpp
#include <cu_managed/cuda_error.cuh>

CUDA_CHECKED_CALL(cudaMallocManaged(&ptr, bytes));
CUDA_CHECK_ERROR();
```

`CUDA_CHECKED_CALL(expr)` calls `CUDA::checkError(expr, __FILE__, __LINE__)`
and throws `CUDA::error` when `expr` does not return `cudaSuccess`.
`CUDA_CHECK_ERROR()` checks the pending result from `cudaGetLastError()`.
`CUDA::error` derives from `std::runtime_error`; the checked-call constructors
include the source file, line, and CUDA error string in `what()`. These are
host-side helpers; device-side failures follow the allocation contract above.

## Device error reporting

A device allocation failure cannot be caught on the host. If a kernel must
report failure rather than trap:

- call `try_allocate` in the kernel;
- write a status flag to managed or device memory;
- return the flag to the host, and check the kernel launch/synchronization
  error separately.

A trap aborts the kernel; the host observes it as a launch or synchronization
error, not as a C++ exception.
