# STL allocators

`<cu_managed/stl_allocator.hpp>` provides a standard C++ allocator backed by
the global managed heap.

```cpp
#include <cu_managed/stl_allocator.hpp>
#include <vector>

std::vector<float, cu_managed::stl_allocator<float>> values(1024);
// fill values on the host
kernel<<<1, 1>>>(values.data(), values.size());
```

The vector object remains a normal **host object**. Only its element buffer is
allocated from the managed heap, so `values.data()` is a managed/UVA pointer
that a CUDA kernel can read or write. Do not pass the container object itself to
a kernel; pass `data()` and the element count.

## Allocator selection

`cu_managed::stl_allocator<T>` chooses its backing heap at construction:

- with the default `host_malloc` policy, the allocator chooses at construction:
  managed when the global heap is initialized, otherwise the ordinary C++
  `std::allocator` fallback;
- `none` requires the managed heap;
- `host_only` always uses ordinary host allocation.

You can force a mode explicitly:

```cpp
cu_managed::stl_allocator<float> managed(true);
cu_managed::stl_allocator<float> host_only(false);
```

A vector created before `initHeap()` therefore remains on the ordinary host
heap. A vector created after `initHeap()` uses the managed heap. The heap must
stay alive until all managed containers have been destroyed.

## Type and alignment requirements

Managed allocations have the alignment configured by
`heap_config::dataAlignment` (for example 16, 32, or 64 bytes). An allocator
with `managed_ == true` throws `std::bad_alloc` if `alignof(T)` exceeds that
alignment. The ordinary `std::allocator` fallback supports C++17 over-aligned
types.

For device consumption, the element type must be device-accessible or the
kernel must treat the storage as raw bytes. Trivially copyable payloads are the
safest choice. The container object itself is host-side C++ machinery; pass
`data()` and the element count to the kernel rather than the container object.

`std::basic_string` is allocator-aware, but it is not a reliable device payload:
implementations use small-string optimization (SSO), so short strings keep
their characters inline in the host-side string object rather than in the
managed allocation. The allocator only guarantees managed storage for a
string's heap-allocated character buffer. Use a vector or explicitly allocated
buffer for buffer data intended for device access.

## Container object versus element storage

There are deliberately no `managed_vector` or `managed_string` aliases. Such
names would suggest that the container object and all of its members are
device-accessible. They are not: the allocator only places the element storage
on the managed heap.

`std::allocator`-style node containers (`std::list`, `std::map`, …) can also
use `stl_allocator<T>`; their nodes are allocated from the managed heap. The
container object and its iterator/algorithm methods remain host-side. Do not
assume that a node's contents are a contiguous device-visible buffer.

## CMake integration

Containers using the allocator require the host API implementation:

```cmake
cu_managed_configure(my_app)
cu_managed_enable_host_api(my_app)
```

The source is plain C++, but the link still requires CUDA and the generated
host implementation, as with every `cu_managed::host` consumer.
