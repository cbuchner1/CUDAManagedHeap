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

---

[Back to README](../README.md)
