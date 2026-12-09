# Global Device `new`/`delete`

[include/cu_managed/heap.cuh](../include/cu_managed/heap.cuh)
redirects device `new`/`delete` to one global managed heap in every
translation unit that includes it. The example wrapper
`examples/cudamanagedheap_newdelete.cuh` includes the configuration header,
which in turn includes the installed header. It requires relocatable device
code and device linking; `cu_managed_heap()` enables
`CUDA_SEPARABLE_COMPILATION` on the target:

```sh
cmake --build --preset nvcc --target cudamanagedheap_newdelete
./build/nvcc/cudamanagedheap_newdelete

cmake --build --preset clang --target cudamanagedheap_newdelete
./build/clang/cudamanagedheap_newdelete
```

The example has three CUDA translation units and verifies that allocations made
by `new` in all of them come from the same heap. It uses a shared configuration
header,
[examples/cudamanagedheap_newdelete_config.cuh](../examples/cudamanagedheap_newdelete_config.cuh):

```cpp
#define CMH_MIN_CHUNK_SIZE 0x10
#define CMH_NEWDELETE_HEAPARGS 16384, 8, 16, 2, true, true
#include <cu_managed/heap.cuh>
```

Every translation unit includes the example wrapper, which includes this
configuration header first. Applications should use the same pattern so that
the heap type, chunk size, and global device heap symbol match in every TU.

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

All TUs must use the same `CMH_MIN_CHUNK_SIZE` and
`CMH_NEWDELETE_HEAPARGS` settings and the same
`CMH_DO_NOT_REPLACE_HEAP` value. `cu_managed::initHeap()` must be called
before any kernel uses `new`/`delete`.

## Array allocations and nvcc's element-count cookie

nvcc writes the element count in an 8-byte cookie directly in front of the
pointer returned by a device array-new. The device array operators therefore
reserve `cu_managed::arrayCookieOverhead` (one `CMH_DATA_ALIGNMENT` unit) in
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
