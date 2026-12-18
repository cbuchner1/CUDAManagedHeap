# Concurrency and scope limitations

## Current model: one process-global heap

CUDAManagedHeap currently supports exactly one **global** managed heap per
process and device link:

- `initHeap()` initializes it; `destroyHeap()` destroys it.
- `heap_scope` owns that one global heap.
- Nested or concurrent global `heap_scope` objects are rejected.
- Global device `new`/`delete` are bound to the single `deviceHeap` symbol.
- `device_heap_scope` rewrites that symbol for the whole process/device while
  the scope is active; it is not thread-local, stream-local, or kernel-local.
- `cu_managed::host` and `cu_managed::allocate` resolve the same global
  singleton.

The heap's allocator is internally concurrent: multiple host threads or device
threads can allocate from the *same* heap through explicit calls once it is
initialized. What is not supported is selecting a different ambient heap per
thread, stream, kernel, or translation unit.

## Local heaps are explicit, not ambient

Local heaps created with `ManagedHeap::create()` are independent and may be
used concurrently through explicit APIs:

```cpp
auto local = ManagedHeap<...>::create(...);

void* block = cu_managed::allocate_on(*local, bytes);
auto object = cu_managed::make_host_unique_on(*local, args...);
// or pass local to a kernel and use allocate_array_on / make_host_unique_on there
```

This is the supported way to give workers private heaps today. It does not make
`cu_managed::allocate`, `new`, or `device_heap_scope` thread-local.

## Lifetimes

- A local heap must outlive every thread and kernel using it.
- The global heap must be quiesced before `destroyHeap()`; see the lifetime
  contract in [global device new/delete](device-new-delete.md).
- Scope destructors log and terminate on cleanup failure rather than silently
  leaving a half-destroyed heap.

## Multiple devices

`deviceHeap` is a device global, so each CUDA device has its own copy of the
symbol. The host side, however, has one `hostHeap` pointer and one initialized
arena. The current API implicitly assumes one device:

- `initHeap()` allocates the arena and writes `deviceHeap` for the device that
  is current at initialization.
- A kernel on another device sees that device's own `deviceHeap`, which is null
  unless it was explicitly written there.
- `device_heap_scope` writes the symbol for the current device only; it can
  redirect device 0 and device 1 independently if host threads call
  `cudaSetDevice` and enter separate scopes.
- Pointing two devices' symbols at the **same** `heap_t` is not supported.
  The allocator's system-scope atomics do not make a managed arena a portable
  cross-device concurrent allocator, and managed-page migration/coherence makes
  that configuration unsafe.

There are three possible outcomes with two devices:

1. Only one device was initialized: the other device's `deviceHeap` is null,
   and device `new` traps.
2. Each device has its own local heap and its own `device_heap_scope`: this can
   work, but requires explicit `cudaSetDevice` management and is not automatic.
3. Both devices point at the same heap: concurrent kernels can race/corrupt
   the shared metadata; this is unsupported.

The global heap now records the device that initialized it. Host-facing
`initHeap`, `destroyHeap`, `allocate`, `deallocate`, `try_allocate`, and
`try_deallocate` reject or return null for a different current device.
`device_heap_scope` checks that its heap belongs to the current device and
terminates if the current device changes before restoration. `allocate_on` and
`make_host_unique_on` check the local heap's recorded device on the host.

Raw `ManagedHeap::alloc`/`dealloc`, and device-side explicit pointers, cannot
perform a host device check; passing a heap to a kernel on the wrong device
remains the caller's responsibility. A per-device heap map or the
explicit-context design remains the general solution.

## Why not thread-local device scopes?

A quick toolchain check with nvcc 12.9 and `sm_70` showed:

- `thread_local` in device code is rejected:
  `cannot use thread_local specifier for variable declarations in device code`;
- `__device__ __thread` compiles, but in a single-kernel test every thread
  observed the same value, so it cannot provide per-thread heap selection.

Consequently the thread-local variant is not viable on
this toolchain without an explicit per-thread context array or kernel argument.

## Future designs

The recorded alternatives are kept as local design notes outside the committed
documentation set:

- thread-local scopes — blocked on device TLS support on the tested toolchain;
- explicit heap contexts — the generic alternative, not implemented.

Until one of them is implemented, treat the library as
**single-process/single-global-scope**, with explicit local heaps for
concurrent workers.
