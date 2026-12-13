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
```

## Selecting the heap configuration

Call `cu_managed_configure()` once per target. It generates one
`<cu_managed/heap_config.hpp>` that every translation unit of that target sees:

```cmake
cu_managed_configure(my_app
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16
    RESET_FREED_PAGES ON
    USE_COALESCING ON
    MAX_POOL_PERCENT 90)
```

The generated header defines `cu_managed::heap_config : DefaultHeapConfig`.
Without a call, the installed default header aliases `heap_config` to
`DefaultHeapConfig`. Keeping the configuration in one generated header replaces
the old `CMH_NEWDELETE_HEAPARGS`/`CMH_MIN_CHUNK_SIZE`/`CMH_DATA_ALIGNMENT`
macros.

## Choosing the heap integration

For the global device `new`/`delete` replacement:

```cmake
cu_managed_enable_global_heap(my_app)
```

This links `cu_managed::heap`, enables relocatable device code/device linking,
and installs the device `new`/`delete` replacements.

For managed objects that only need class-specific allocation:

```cmake
cu_managed_enable_managed_objects(my_app)
```

This links `cu_managed::allocator` and enables RDC/device linking without the
global replacement. The old names `cu_managed_heap()` and
`cu_managed_object()` remain as deprecated aliases.

Use `<cu_managed/allocator.cuh>` for explicit allocator use:

```cpp
#include <cu_managed/allocator.cuh>  // cu_managed::AllocatorFor<...>
```

Use `<cu_managed/heap.cuh>` for global device `new`/`delete`:

```cpp
#include <cu_managed/heap.cuh>
```

Define `CMH_DO_NOT_REPLACE_HEAP=1` before the first inclusion to include
`heap.cuh` without installing the replacements. Prefer
`<cu_managed/allocator.cuh>` when only the allocator is needed.

Set `CMAKE_CUDA_ARCHITECTURES` to a supported architecture (for example `70`);
the heap uses system-scope atomics, so very old architectures are not suitable.
Both the C++ and CUDA standards should be at least C++20.

## Installation

```sh
cmake --install build/nvcc --prefix /path/to/prefix
# then:
find_package(cu_managed CONFIG REQUIRED)
```

The install tree contains `include/cu_managed/` and
`lib/cmake/cu_managed/`, including `cu_managedHelpers.cmake` and the
configuration-header template. The implementation class remains
`GPUTools::ManagedHeap`; the public aliases are `cu_managed::Allocator` and
`cu_managed::AllocatorFor`. `<cu_managed/managedheap.cuh>` is retained as a
compatibility wrapper around `<cu_managed/allocator.cuh>`.

---

[Back to README](../README.md)
