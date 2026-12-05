# CMake Integration

The installable interface targets are:

```text
cu_managed::allocator   # managed heap headers
cu_managed::heap        # global device new/delete header
```

Use it from a parent project:

```cmake
add_subdirectory(external/CUDAManagedHeap)
# or: find_package(cu_managed CONFIG REQUIRED)

target_link_libraries(my_app PRIVATE cu_managed::allocator)
```

Use `<cu_managed/allocator.cuh>` for explicit allocator use:

```cpp
#include <cu_managed/allocator.cuh>  // cu_managed::Allocator
```

Use `<cu_managed/heap.cuh>` for global device `new`/`delete`; it also includes
the allocator:

```cpp
#include <cu_managed/heap.cuh>  // replaces device new/delete by default
```

`<cu_managed/heap.cuh>` replaces device `new`/`delete` by default. Define
`CMH_DO_NOT_REPLACE_HEAP=1` before its first inclusion to suppress that
replacement. Do not include both headers expecting the allocator-only behavior
unless you have defined the opt-out macro.

Prefer `<cu_managed/allocator.cuh>` when only the allocator is needed. It avoids
the replacement entirely and has the same effect as defining
`CMH_DO_NOT_REPLACE_HEAP=1` before including `heap.cuh`. The macro is useful
only when a translation unit includes `heap.cuh` indirectly or when include
selection cannot be changed locally; otherwise use the allocator header.

For applications that need non-default heap parameters, put the macros in a
project-specific configuration header and include the library header from there:

```cpp
// my_heap_config.cuh
#pragma once
#define CMH_MIN_CHUNK_SIZE 0x20
#define CMH_NEWDELETE_HEAPARGS 32768, 8, 16, 2, true, true
#include <cu_managed/heap.cuh>
```

All device-linked TUs must include that same configuration header.

The device new/delete header additionally requires per-target RDC setup:

```cmake
cu_managed_heap(my_app)
```

Set `CMAKE_CUDA_ARCHITECTURES` to a supported architecture (for example `70`);
the heap uses system-scope atomics, so very old architectures are not suitable.
Both the C++ and CUDA standards should be at least C++20.

For managed objects using `<cu_managed/object.cuh>`, use:

```cmake
cu_managed_object(my_app)
```

This links the allocator interface and enables RDC/device linking without
installing global device `new`/`delete` replacement. See
[Managed objects](managed-objects.md).

To install the package for another project:

```sh
cmake --install build/nvcc --prefix /path/to/prefix
# then:
find_package(cu_managed CONFIG REQUIRED)
```

The install tree contains `include/cu_managed/` and
`lib/cmake/cu_managed/`, including `cu_managedHelpers.cmake`. The
implementation class remains `GPUTools::ManagedHeap`; the public alias is
`cu_managed::Allocator`. `<cu_managed/managedheap.cuh>` is retained as a
compatibility wrapper around `<cu_managed/allocator.cuh>`.

---

[Back to README](../README.md)
