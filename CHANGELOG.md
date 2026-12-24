Change Log / Release Log for CUDAManagedHeap
============================================

**Version 0.7.3 — 2026-12-24**

- Replace the allocator's shared-memory warp-coalescing metadata with warp
  ballot/shuffle primitives. The coalesced allocation size and per-lane offsets
  are computed by a warp prefix sum, and the allocated base pointer is broadcast
  with `__shfl_sync`; the shared-memory `warp_sizecounter`/`warp_res` arrays are
  gone. This removes the shared-memory racecheck warnings in
  `alloc_internal_coalesced`, including the partial-warp path.
- Add the opt-in `cu_managed_check_racecheck` CMake target for running the
  managed-heap test binaries under compute-sanitizer racecheck.
- Add the opt-in `cu_managed_check_cpu_memcheck` CMake target for running
  CPU-oriented test binaries under Valgrind memcheck.
- Add the opt-in `CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS` build option for
  AddressSanitizer/UndefinedBehaviorSanitizer CPU-only test builds.

**Version 0.7.2 — 2026-12-24**

- Fix high-contention page-based allocation/free hangs. Add explicit
  per-iteration warp synchronization to the `warp_serial` page allocator loop
  and replace the unfair page-allocation test-and-set spinlock with a FIFO
  ticket lock with backoff.
- Add `ManagedHeapTest.PageBasedHighContentionAllocFree`, which exercises two
  live page-sized allocations per thread at full occupancy.
- Remove two obsolete future-work notes from the README.
- Document the relationship between CUDAManagedHeap and the CUDA device heap.

**Version 0.7.1 — 2026-12-21**

- Fix the nvcc host-pass link failure caused by using the CUDA device builtin
  `warpSize` from host code in the allocator hash path. The host pass now uses
  the host warp width (32) while device code keeps the native `warpSize`.

**Version 0.7.0 — 2026-12-20**

- Split the CMake surface into `cu_managed::library` and `cu_managed::runtime`; application-only headers moved to `include/cu_managed_application/cu_managed/`.
- Removed `cu_managed::allocator` and `cu_managed::heap` target names in favor of `library`/`runtime`.
- Removed pointer-only fallback APIs `host::allocate_or_malloc`, `host::deallocate_or_free`, `allocate_bytes`, and `deallocate_bytes`; use `allocate_raw`/`deallocate_raw` or the managed ownership types.
- Removed the deprecated `<cu_managed/managed_ptr.cuh>` forwarding header.
- Added `HostFallbackObject` for explicit host-fallback object policies.
- Curated the `cu_managed_host` installed header set and moved it to a host-only include root.
- Added the compatibility matrix for the codextest/Jacusi and cuSTL consumers.

**Version 0.6.6 — 2026-12-20**

- Add `allocation_fallback::host_only`, `is_supported_allocation_v<T, Fallback>`, and policy-aware alignment checks for raw arrays, host allocation, and `Object`.
- Make `Object` allocation alignment-aware for host/device-over-aligned types, add `BasicObject` policies (`Object`, `ManagedObject`, `HostOnlyObject`), and use arena ownership checking for host pointer-only fallback deletion.
- Lower the default `maxPoolPercent` from 90 to 50 for a less aggressive automatic arena reservation.
- Add the standalone CUDA-free `cu_managed_host` package and target, with a host-fallback smoke test.
- Add `CUDAMANAGEDHEAP_VERSIONED_INSTALL` and switch CMake package compatibility to `ExactVersion`.
- Add the compatibility matrix for the codextest/Jacusi and cuSTL consumers.

**Version 0.6.5 — 2026-12-20**

- Enable `LARGE_ALLOCATIONS` by default, using 64-bit page-table chunk sizes and permitting single allocations above 4 GiB.
- Update tests and documentation for the default large-allocation mode.
- Add the public `<cu_managed/cuda_error.cuh>` header exposing `CUDA::error`, `CUDA::checkError`, `CUDA_CHECKED_CALL`, and `CUDA_CHECK_ERROR`.

**Version 0.6.4 — 2026-12-20**

- Expand Doxygen developer documentation for the main API surfaces: managed and device smart pointers, runtime arrays, raw allocation, lifetime utilities, synchronization, atomics, host API, global heap lifecycle, allocators, and launch helpers.
- Include public smart-pointer and memory implementation headers in the generated API reference while excluding internal allocator implementation headers.
- Add the centered project logo to the README.
- Document the Doxygen filtering and public API reference coverage.
- Add the opt-in `CUDAMANAGEDHEAP_BUILD_STRESS_TESTS` stress tier and the `cu_managed_check_sanitizers` developer target.

**Version 0.6.3 — 2026-12-19**

- Add the public `<cu_managed/atomic.cuh>` system-scope atomic facade with `system_atomic_ref` and `system_fence`.
- Default device operations use `cuda::atomic_ref` with system-scope memory ordering; provide a narrow relaxed direct mode for allocator metadata.
- Route the mutex, managed smart-pointer reference counts, and allocator metadata wrappers through the facade.
- Add host/device atomic-facade tests, including load value preservation, device-local operations, typed operations, and memory-order cases.

**Version 0.6.2 — 2026-12-19**

- Add move-only `managed_raw_allocation` RAII ownership for provenance-aware raw allocations.
- Add `make_managed_raw_allocation<Fallback>(bytes, alignment)` and retain the recorded allocation source across heap lifetime changes.

**Version 0.6.1 — 2026-12-19**

- Make `deallocate_raw` inline so multi-translation-unit RDC/device-link builds do not produce duplicate definitions.
- Use `cuda::atomic_ref` for the CUDA path of `system_mutex`, so device-local lock words (such as containers on a device stack) work without issuing invalid local-memory system atomics.
- Add regression tests for device-local mutexes and for multiple translation units including `<cu_managed/memory>`.

**Version 0.6.0 — 2026-12-19**

- Add public host/device `system_mutex`, `system_lock_guard`, and address-ordered `dual_system_lock`.
- Add portable `construct_at`, `default_construct_at`, `destroy_at`, `destroy_range`, and `relocate_construct`.
- Add typed host/device raw-allocation policies and provenance-aware `raw_allocation` handling.
- Add runtime-sized, fallback-aware `managed_raw_array<T, fallback>` with aligned host fallback and `managed_shared_ptr<T[]>` / `managed_weak_ptr<T[]>` array specializations.
- Add public heap alignment diagnostics and enforce alignment in host allocation helpers.
- Add tests, documentation, examples, and a negative compile check for bounded array factories.
- Retain `managed_ptr.cuh` as a deprecated forwarding header through 0.6.x; removal is scheduled for 0.7.0.

**Version 0.5.2 — 2026-12-19**

- Add the public `<cu_managed/memory>` smart-pointer/allocator umbrella.
- Move smart-pointer, allocator, array-header, and heaputils implementation headers into `cu_managed::detail`.
- Expose the public allocator aliases through `allocator.cuh`; retain `managed_ptr.cuh` as a deprecated forwarding header.

**Date:** 2025-07-06

Initital commit based on master branch of repository https://github.com/ComputationalRadiationPhysics/scatteralloc
