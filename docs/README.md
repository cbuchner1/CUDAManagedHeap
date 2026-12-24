# Documentation

- [Heap configuration](heap-configuration.md) — page size, minimum chunk size,
  alignment, pool constraints.
- [Arena internals](arena-internals.md) — growth, lazy metadata, page state,
  and relationship to the CUDA device heap.
- [Testing](testing.md) — presets, CTest, resource controls, sanitizer.
- [CMake integration](cmake-integration.md) — installed targets, helpers,
  package use.
- [Managed objects](managed-objects.md) — `Object` and `make_host_unique`,
  host/device lifetime rules.
- [Pinned-stack threads](pinned-stack.md) — pinned mapped worker stacks and
  `cu_managed_main`.
- [Global device new/delete](device-new-delete.md) — opt-in RDC replacement.
- [Error handling](error-handling.md) — two-layer host/device contract.
- Host-only API: `<cu_managed/host.hpp>` for plain C++ consumers.
- [STL allocators](stl-allocators.md) — `stl_allocator` for managed element storage.
- [Managed smart pointers](managed-smart-pointers.md) — `host_unique_ptr`, `device_unique_ptr`, `device_shared_ptr`, `device_weak_ptr`, `device_intrusive_ptr`, `managed_shared_ptr`, `managed_weak_ptr`, `managed_intrusive_ptr`.
- [Memory utilities](memory-utilities.md) — lifetime helpers, raw allocation, provenance, arrays, alignment.
- [Synchronization](synchronization.md) — `system_mutex`, guards, and dual locking.
- [System atomics](atomics.md) — `system_atomic_ref` and `system_fence`.
- [Concurrency and scope limitations](concurrency.md) — current single-process model.
- [Contributing](../CONTRIBUTING.md) — DCO and documentation build
- [Known weaknesses](../WEAKNESSES.md)
- [Differences from the paper](../PAPER_DIFFERENCES.md)
