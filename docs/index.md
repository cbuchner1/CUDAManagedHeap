# CUDAManagedHeap

CUDAManagedHeap is a CUDA managed-memory heap that works for CPU and GPU
objects alike. The heap structure and the blocks it allocates live in managed
memory, so allocation, ownership, and system-scope synchronization can cross
the host/device boundary.

This documentation covers heap configuration, allocator internals, managed
objects and smart pointers, memory utilities, synchronization, testing, and
CMake integration.

## Projects using CUDAManagedHeap

- [cuSTL](https://github.com/cbuchner1/cuSTL) — a subset of the STL for CUDA & CPU, built on CUDAManagedHeap's managed heap, object lifetime, and system-scope synchronization facilities. See the [cuSTL developer documentation](https://cbuchner1.github.io/cuSTL/).

```{toctree}
:maxdepth: 2
:caption: Guides

heap-configuration
arena-internals
managed-objects
managed-smart-pointers
memory-utilities
synchronization
atomics
device-new-delete
pinned-stack
error-handling
stl-allocators
concurrency
testing
cmake-integration
api/index
```
