# Global Device `new`/`delete`

[application_include/cu_managed/heap.cuh](../application_include/cu_managed/heap.cuh)
redirects device `new`/`delete` to one global managed heap in every
translation unit that includes it. The example sources include
`<cu_managed/heap.cuh>` directly from the `cu_managed::runtime` target. It
requires relocatable device code and device linking;
`cu_managed_enable_global_heap()` enables `CUDA_SEPARABLE_COMPILATION` on the
target:

```sh
cmake --build --preset nvcc --target cudamanagedheap_newdelete
./build/nvcc/cudamanagedheap_newdelete

cmake --build --preset clang --target cudamanagedheap_newdelete
./build/clang/cudamanagedheap_newdelete
```

The example has three CUDA translation units and verifies that allocations made
by `new` in all of them come from the same heap. Its configuration comes from
`cu_managed_configure()` in CMake; no comma-separated macro is required.

```cmake
cu_managed_enable_global_heap(cudamanagedheap_newdelete)
```

Every translation unit must see the same generated
`<cu_managed/heap_config.hpp>`. The old `CMH_NEWDELETE_HEAPARGS` mechanism has
been removed.

For Clang, `llvm-offload-binary` must be on `PATH` at build time; it is part of
the `llvm-22` package. The Clang target also launches its kernels through host
`cudaLaunchKernel` wrappers in their defining translation units. With the
current Clang 22/23 CUDA toolchains, a cross-translation-unit `<<<>>>` launch
fails in `nvlink` even though the shared `new`/`delete` mechanism itself works.

[application_include/cu_managed/launch.cuh](../application_include/cu_managed/launch.cuh) removes the
boilerplate from those wrappers: a launcher next to the kernel definition is
just `cu_managed::launchKernel(kernel, grid, block, args...)`, or
`cu_managed::launchKernelOn(kernel, stream, grid, block, args...)` for a
non-default stream. The launcher must still be defined in the translation unit
that defines the kernel.

The canonical allocation vocabulary is:

```cpp
cu_managed::allocate(bytes);
cu_managed::deallocate(ptr);
cu_managed::allocate_array<T>(count);
cu_managed::deallocate_array(ptr);
cu_managed::make_host_unique<T>(...);
cu_managed::make_host_unique_on(heap, ...);
```

`allocate`/`deallocate` are the raw payload allocator behind the replacements;
they have no array cookie and run no constructors. `allocate_array` default
constructs every element and stores the element count in a small header, so
`deallocate_array` can destroy the elements and release the storage. The
header has the same layout on host and device, which makes host/device
cross-deletion of managed arrays safe.

Raw array storage without construction is available as
`allocate_raw_array<T>` / `deallocate_raw_array(ptr)`.

Both forms assume `alignof(T) <= cu_managed::heap_config::dataAlignment`.
`allocate_array<T>` requires a default constructor; like `new T[n]`, it leaves
scalar elements uninitialized. `cu_managed::Object` and its device-new
replacements honour over-aligned object types through the aligned host
allocation path; while the managed heap is active, a type whose alignment
exceeds the configured heap alignment is rejected with `std::bad_alloc` (or a
device trap) rather than silently returned under-aligned. Host-fallback
`Object` allocations made before heap initialization can be deleted after heap
initialization; the pointer-only host fallback helper performs an arena
ownership check instead of assuming "heap is active means managed allocation".
Large-allocation mode is enabled by default, so
single allocations above 4 GiB are supported; disabling it keeps the compact
32-bit PTE layout. The global `new[]`/`delete[]` replacements
remain available when ordinary C++ array semantics (and nvcc's cookie
behaviour) are required; those replacements are device-only, so use
`allocate_array` when host/device cross-deletion matters.

All TUs must use the same generated `cu_managed::heap_config`.
`cu_managed::initHeap()` or `cu_managed::heap_scope` must run before any kernel
uses `new`/`delete`.
`cu_managed_main` no longer owns the heap; compose it explicitly with
`heap_scope` and `run_on_pinned_stack`.

## Local-heap allocation and device new/delete redirection

For an explicitly owned heap there are matching helpers:

```cpp
cu_managed::allocate_on(heap, bytes);
cu_managed::deallocate_on(heap, ptr);
cu_managed::allocate_array_on<T>(heap, count);
cu_managed::deallocate_array_on(heap, ptr);
```

The heap reference must be device-accessible when used from device code
(create the heap object with `ManagedHeap::create()`).

Local heaps and `device_heap_scope` are CUDA-translation-unit facilities. The
allocator headers cannot be compiled by a plain C++ compiler, and the host-only
`cu_managed::host` API exposes only the global heap.

To make the ordinary device `new`/`delete` operators use a local heap for a
scope, use:

```cpp
cu_managed::device_heap_scope redirect(*local_heap);
object = new LocalType(...);   // device new now uses local_heap
```

`device_heap_scope` rewrites the process/device-wide `deviceHeap` symbol and
restores the previous heap when it goes out of scope. The local heap must have
the same `cu_managed::heap_t` type as the global configuration, and concurrent
scopes are not supported. If restoring the previous heap fails, the destructor
logs the error and calls `std::terminate()`; continuing with a dangling
`deviceHeap` would be worse. Host `new`/`delete` are not redirected; use the
explicit `*_on` helpers or `make_host_unique_on()` on the host.

## Concurrency limitation

The current library has one process-global heap bound to the device that
initialized it, and one device-wide `deviceHeap` symbol. Host-facing APIs and
`device_heap_scope` reject a different current device. See
[Concurrency and scope limitations](concurrency.md).

## Heap lifetime contract

See [Error handling](error-handling.md) for the two-layer `try_*` /
throwing-or-trapping contract.

`initHeap` and `destroyHeap` are serialized against each other with a mutex.
They are **not** a lock around allocation. No thread may call `allocate`,
`deallocate`, `new`, or `delete` while `destroyHeap()` is running, and no kernel
may still be using the heap. `destroyHeap()` synchronizes CUDA work before it
frees the arena, but it cannot protect concurrent host allocations. Callers
must quiesce allocations and kernels first; `heap_scope` follows the same rule.
If a scope destructor cannot restore/destroy the heap, both `heap_scope` and
`device_heap_scope` log the error and call `std::terminate()`. Explicit
`destroyHeap()` remains the non-terminating API that reports errors.

## Disabling the device new/delete replacement

Replacement mode is a **device-link-wide** configuration, not a per-file
choice. Disable it in the generated configuration:

```cmake
cu_managed_configure(my_app
    ...
    REPLACE_DEVICE_NEW_DELETE OFF)
```

This records the decision in `heap_config` and defines
`CU_MANAGED_REPLACE_DEVICE_NEW_DELETE 0`, so no translation unit installs the
global device `new`/`delete` replacements.

Do not mix replacement and non-replacement TUs in one device link; all TUs must
agree. If only the allocator is needed and the replacement is never wanted,
include `<cu_managed/allocator.cuh>` directly. Host-only code should use
`<cu_managed/host.hpp>`/`cu_managed::host`; replacement mode does not apply
there.

## Host-only consumers

Plain C++ translation units should include `<cu_managed/host.hpp>` and call
`cu_managed_configure(target)` followed by
`cu_managed_enable_host_api(target)`. The helper requires the generated
configuration and compiles the host implementation into the target; it has no
precompiled-default fallback. The
`cu_managed::host` namespace provides `initHeap`, `initHeapIfAvailable`,
`reinitHeap`, `destroyHeap`, `allocate`/`deallocate`,
`allocate_array`/`deallocate_array`, `make`, and malloc/free fallback helpers.
This removes the need for project-specific host heap facades.

This is a **plain C++ source API, not a CUDA-free link**: the final target still
needs the CUDA runtime and a device link. The host implementation is compiled
into the target and linked with `CUDA::cudart`; CMake performs the device-link
step.

## Array allocations and nvcc's element-count cookie

nvcc writes the element count in an 8-byte cookie directly in front of the
pointer returned by a device array-new. The device array operators therefore
reserve `cu_managed::arrayCookieOverhead` (one `heap_config::dataAlignment` unit) in
front of the payload, so `new T[n]` cannot overwrite the preceding heap chunk.
This applies to the global operators in `heap.cuh` and to the managed-object
array operators in `object.cuh`.

Consequences:

- Release device array pointers with `delete[]`, not with a raw
  `heap->dealloc(ptr)` or `cu_managed::freeDevice(ptr)`: the array pointer is
  offset by the cookie reservation. Single-object `new`/`delete` pointers are
  unchanged and can still be freed through the heap directly.
- The global replacements only exist in the device pass (they are guarded by
  `__CUDA_ARCH__`). nvcc's host pass also sees `heap.cuh`, and a host-side
  replacement would route all host `new` calls into the managed heap.
- Do not mix allocation and release across host and device for arrays: an array
  created by host `new[]` is not shifted the same way as one created in device
  code.

---

[Back to README](https://github.com/cbuchner1/CUDAManagedHeap/blob/master/README.md)
