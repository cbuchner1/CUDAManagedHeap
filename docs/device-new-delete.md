# Global Device `new`/`delete`

[include/cu_managed/heap.cuh](../include/cu_managed/heap.cuh)
redirects device `new`/`delete` to one global managed heap in every
translation unit that includes it. The example wrapper
`examples/cudamanagedheap_newdelete.cuh` includes the installed header. It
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

[include/cu_managed/launch.cuh](../include/cu_managed/launch.cuh) removes the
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
cu_managed::make<T>(...);
cu_managed::make_on(heap, ...);
```

`allocate`/`deallocate` are the raw payload allocator behind the replacements;
they have no array cookie and run no constructors. `allocate_array` default
constructs every element and stores the element count in a small header, so
`deallocate_array` can destroy the elements and release the storage. The
header has the same layout on host and device, which makes host/device
cross-deletion of managed arrays safe.

Raw array storage without construction is available as
`allocate_raw_array<T>` / `deallocate_raw_array(ptr)`.

Deprecated aliases remain for source compatibility: `alloc`, `dealloc`,
`alloc_array`, `dealloc_array`, `new_array`, `delete_array`, `make_managed`,
`make_managed_on`.

Both forms assume `alignof(T) <= cu_managed::heap_config::dataAlignment`.
`allocate_array<T>` requires a default constructor; like `new T[n]`, it leaves
scalar elements uninitialized. The global `new[]`/`delete[]` replacements
remain available when ordinary C++ array semantics (and nvcc's cookie
behaviour) are required; those replacements are device-only, so use
`allocate_array` when host/device cross-deletion matters.

All TUs must use the same generated `cu_managed::heap_config` and the same
`CMH_DO_NOT_REPLACE_HEAP` value. `cu_managed::initHeap()` or
`cu_managed::heap_scope` must run before any kernel uses `new`/`delete`.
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

To make the ordinary device `new`/`delete` operators use a local heap for a
scope, use:

```cpp
cu_managed::device_heap_scope redirect(*local_heap);
object = new LocalType(...);   // device new now uses local_heap
```

`device_heap_scope` rewrites the process/device-wide `deviceHeap` symbol and
restores the previous heap when it goes out of scope. The local heap must have
the same `cu_managed::heap_t` type as the global configuration, and concurrent
scopes are not supported. Host `new`/`delete` are not redirected; use the
explicit `*_on` helpers or `make_on()` on the host.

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

[Back to README](../README.md)
