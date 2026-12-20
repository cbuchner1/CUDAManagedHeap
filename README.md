# Cuda Managed Heap

<p align="center">
  <img src="images/cudaManagedHeap_Logo.png" alt="CUDAManagedHeap logo" width="512">
</p>

A heap for CUDA using managed memory space that works for CPU and GPU objects alike.

<p align="center">
  <a href="https://cbuchner1.github.io/CUDAManagedHeap/"><strong>Developer documentation</strong></a>
</p>


## About

This is a fork of the ScatterAlloc memory heap that was modernized to also support SM 7.0 and later.
It was modified to live in managed memory (the heap structure itself as well as the blocks it allocates).

This also makes the heap usable from the host, allowing entire objects to reside in managed memory so
they can be shared with the GPU. Code that touches an object from the device must be decorated with
`__host__ __device__`. `cu_managed::Object` provides the class-specific `new`/`delete` path for
objects that need device allocation, while the host and smart-pointer helpers below provide
ownership without per-class allocators.

The allocate() and deallocate() helpers can also be called by host code. System wide atomics are used
in CUDA code to allow the CPU and GPU access the heap concurrently. The host side uses operations
from the \<atomic\> header. `<cu_managed/stl_allocator.hpp>` supplies an STL allocator for container
element storage on the managed heap.

### Managed smart pointers

`<cu_managed/memory>` adds standard-library-style ownership helpers for managed objects:

- `cu_managed::host_unique_ptr` / `make_host_unique` — host-owned unique access to a managed object;
  the device may use `get()`, but does not own or delete it.
- `cu_managed::device_unique_ptr` / `make_device_unique` — device-local unique ownership; the object
  is created, used, and destroyed on the device. There is intentionally no host/device ownership
  handoff.
- `cu_managed::device_shared_ptr` / `make_device_shared` — device-only shared ownership using
  device-scope atomics; `device_weak_ptr` provides device-only weak observation; the host must
  not access their control blocks.
- `cu_managed::device_intrusive_ptr` / `make_device_intrusive` — device-only intrusive
  ownership for types deriving from `device_ref_counted`, using device-scope atomics.
- `cu_managed::managed_shared_ptr` / `make_managed_shared` — shared ownership with a control block in
  managed memory and system-scope reference counting, so host and device copies can be released
  concurrently.
- `cu_managed::managed_weak_ptr` — weak observation of a shared managed object.
- `cu_managed::managed_intrusive_ptr` / `make_managed_intrusive` — intrusive ownership for types
  deriving from `cu_managed::managed_ref_counted`.

See [Managed smart pointers](docs/managed-smart-pointers.md) for requirements, a choosing guide, and benchmark notes.

### Memory, lifetime, and synchronization utilities

- `<cu_managed/atomic.cuh>` — host/device `system_atomic_ref` and
  `system_fence`.
- `<cu_managed/sync.cuh>` — host/device `system_mutex`, `system_lock_guard`, and
  address-ordered `dual_system_lock`.
- `<cu_managed/memory>` — `construct_at`, `default_construct_at`, `destroy_at`,
  `destroy_range`, `relocate_construct`, explicit-fallback raw allocation,
  provenance-aware `raw_allocation`, RAII `managed_raw_allocation`, runtime
  shared/raw arrays, `is_heap_aligned_v<T>`, and the policy-aware
  `is_supported_allocation_v<T, Fallback>`.
- `<cu_managed/allocation_policy.hpp>` — the `allocation_fallback` policy
  (`none`, `host_malloc`, `host_only`) and alignment-support queries.
- CMake exposes `cu_managed::library` for the library headers and
  `cu_managed::runtime` for the application headers (`heap.cuh`, `launch.cuh`,
  `main.cuh`, `pinned_thread.cuh`). Applications opt into global device
  `new`/`delete` by including `<cu_managed/heap.cuh>` from the runtime component.
- CPU-only clients can consume the standalone `cu_managed_host` package
  (`cu_managed_host::host_only`) without CUDA; its installed header set is
  curated to host-safe headers; see
  [CMake integration](docs/cmake-integration.md#host-only-package).

See [Memory utilities](docs/memory-utilities.md) and
[Synchronization](docs/synchronization.md).

See [PAPER_DIFFERENCES.md](PAPER_DIFFERENCES.md) for where this implementation differs from the
ScatterAlloc paper and which differences were inherited from the HZDR fork.

Known structural, concurrency, performance, and API weaknesses—together with
hardening guidance—are documented in [WEAKNESSES.md](WEAKNESSES.md).


## Compatibility

The CUDA heap and its CPU-only host package share one version. Consumer
libraries require the exact release because the default heap configuration and
host ABI are compile-time properties.

| Consumer | Release | Required package |
|---|---|---|
| codextest (Jacusi) | 0.6.0 | `cu_managed 0.7.0 EXACT` (CUDA) or `cu_managed_host 0.7.0 EXACT` (CPU-only) |
| cuSTL | 0.4.0 | `cu_managed 0.7.0 EXACT` (CUDA) or `cu_managed_host 0.7.0 EXACT` (CPU-only) |

All targets contributing managed/device code to one final link must use the
same generated `cu_managed::heap_config`. Applications own the global heap
lifecycle and the opt-in global device `new`/`delete` replacement; libraries
should use the managed-object path and explicit allocation APIs instead.

## Heap size and metadata overhead

The default initial heap is 8 MiB, but that is a startup size, not the heap's
final capacity. With an 8 MiB arena, unused space at the end of the last
`regionsize`-page region can dominate the apparent overhead:

| Page size | Metadata overhead | Unused region tail | Total overhead at 8 MiB |
|----------:|------------------:|-------------------:|------------------------:|
| 4 KiB     | 0.39%             | 0.39%              | 0.78%                   |
| 16 KiB    | 0.10%             | 3.02%              | 3.12%                   |
| 64 KiB    | 0.02%             | 12.48%             | 12.50%                  |
| 128 KiB   | 0.01%             | 25.00%             | 25.00%                  |

The 3% figure for 16 KiB pages at 8 MiB is therefore mostly **rounding down to
whole 16-page regions**, not per-page metadata. For a full-region arena the
large-mode metadata overhead is about 0.40% at 4 KiB pages and falls to 0.012%
at 128 KiB pages. See
[Heap configuration](docs/heap-configuration.md#metadata-and-region-overhead)
for the formula and full table.

## Possible use cases

* For passing data containers between CPU and GPU in a producer / consumer pattern.

* When unable to determine in advance how much memory would be required to return a result, allocate a container on the GPU and return it with exactly the size required.

* For implementing e.g. STL-like storage containers that work on CPU and GPU alike.

* For applications that need to do a lot of dynamic memory allocations on GPU. ScatterAlloc has very high performance as it is mostly contention free. See the related paper under Resources.

* For applications that like to share heap space between CPU and GPU

## Projects using CUDAManagedHeap

- [cuSTL](https://github.com/cbuchner1/cuSTL) — a subset of the STL for CUDA & CPU. It provides host/device containers, algorithms, numeric operations, and explicit device execution policies backed by CUDAManagedHeap's managed heap, object lifetime, and system-scope synchronization facilities. See the [cuSTL developer documentation](https://cbuchner1.github.io/cuSTL/).

## Documentation

The documentation site is built with Sphinx from the Markdown guides in `docs/`
and a Doxygen API reference generated from the public headers. The GitHub
Actions workflow builds the site on every pull request. On pushes to `master`,
the deploy job publishes the site to GitHub Pages when the
`CUDAMANAGEDHEAP_DEPLOY_PAGES` Actions variable is enabled. The published site
is at <https://cbuchner1.github.io/CUDAManagedHeap/>. See
[Contributing](CONTRIBUTING.md) for the local documentation build and the
Developer Certificate of Origin requirements.

Detailed documentation is split by topic:

- [Heap configuration](docs/heap-configuration.md)
- [Arena internals](docs/arena-internals.md)
- [Testing](docs/testing.md)
- [CMake integration](docs/cmake-integration.md)
- [Managed objects](docs/managed-objects.md)
- [Managed smart pointers](docs/managed-smart-pointers.md)
- [Memory utilities](docs/memory-utilities.md)
- [Synchronization](docs/synchronization.md)
- [System atomic facade](docs/atomics.md)
- [Pinned-stack threads](docs/pinned-stack.md)
- [Global device new/delete](docs/device-new-delete.md)
- [Host-only consumer API](docs/cmake-integration.md): `<cu_managed/host.hpp>`; call `cu_managed_configure()` before `cu_managed_enable_host_api()`
- [Known weaknesses](WEAKNESSES.md)
- [Differences from the paper](PAPER_DIFFERENCES.md)
- [Documentation index](docs/README.md)
- [Contributing](CONTRIBUTING.md)

## Quick start

```sh
cmake --preset nvcc
cmake --build --preset nvcc
ctest --preset nvcc --output-on-failure
```

The Clang configuration uses `--preset clang`. See [Testing](docs/testing.md)
and [CMake integration](docs/cmake-integration.md) for prerequisites and
installation.

## Examples

- Integration example: explicit `heap_scope` + `run_on_pinned_stack` + `Object`-derived container: [examples/integration/main.cu](examples/integration/main.cu)
- Local heap instance (managed heap object, explicit device pointer): [examples/local_heap/main.cu](examples/local_heap/main.cu)
- `cu_managed_main` convenience header: [examples/managed_main/main.cu](examples/managed_main/main.cu)
- Host-owned unique pointer: [examples/host_unique/main.cu](examples/host_unique/main.cu)
- Device-local unique ownership: [examples/device_unique/main.cu](examples/device_unique/main.cu)
- Shared and weak smart pointers: [examples/managed_shared/main.cu](examples/managed_shared/main.cu)
- Device-only shared smart pointers: [examples/device_shared/main.cu](examples/device_shared/main.cu)
- Device-only intrusive smart pointers: [examples/device_intrusive/main.cu](examples/device_intrusive/main.cu)
- Runtime-sized shared arrays: [examples/managed_array/main.cu](examples/managed_array/main.cu)
- Host/device system mutex: [examples/system_mutex/main.cu](examples/system_mutex/main.cu)
- Intrusive smart pointers: [examples/managed_intrusive/main.cu](examples/managed_intrusive/main.cu)
- STL allocator + managed container: [examples/stl_allocator/main.cu](examples/stl_allocator/main.cu)
- Multi-translation-unit device `new`/`delete`: [docs/device-new-delete.md](docs/device-new-delete.md)
- `cu_managed::Object` inheritance: [docs/managed-objects.md](docs/managed-objects.md)
- Pinned-stack details and restrictions: [docs/pinned-stack.md](docs/pinned-stack.md)

## Additional Notes

The original TU Graz test and benchmarking suite is not available; the
parameterized suite described in [Testing](docs/testing.md) is the current
correctness and stress test set for this fork.

The C++ compiler must be clang 20 or newer. The CUDA compiler can be clang 20+
or nvcc; both are exercised by the `clang` and `nvcc` presets. The tested nvcc
is CUDA 12.9, which supports C++20 (not C++23). A plain configure defaults to
clang; use the presets (or pass `CMAKE_CUDA_COMPILER` explicitly) to choose nvcc.


## Possible Future Improvements

* support for multiple allocation arenas depending on e.g. the allocation size.

* Extending the stress tests to longer randomized runs.

* Multi-device support: a per-device heap map or explicit per-device heap
  contexts, with device-ID guards and one heap per device.

* Concurrent heap scopes: thread-local scopes or explicit heap contexts, so
  workers can use private heaps while the main thread keeps the global heap.
  See [Concurrency and scope limitations](docs/concurrency.md).


## License

CUDAManagedHeap is distributed under the MIT-style license in
[LICENSE](LICENSE). Copyright is retained by the original authors of each
portion of the project:

- **ScatterAlloc implementation and derived portions** retain the copyright
  notices and author attribution of the original authors:
  Copyright (C) 2012 Institute for Computer Graphics and Vision, Graz
  University of Technology; Copyright (C) 2014 Institute of Radiation Physics,
  Helmholtz-Zentrum Dresden - Rossendorf. Authors: Markus Steinberger,
  Bernhard Kainz, Michael Kenzel, and Rene Widera.
- **CUDAManagedHeap-specific additions and modifications** are Copyright
  (C) 2026 Christian Buchner and contributors.
- Individual files may carry their own copyright and author notices; those
  notices govern the corresponding files.

The CUDAManagedHeap notices do not replace or extend copyright in the original
ScatterAlloc code.

## Resources

An archived copy of the research paper behind ScatterAlloc is found
[here.](https://web.archive.org/web/20160201114513/http://www.icg.tugraz.at/Members/steinber/scatteralloc-1)

The MVP project web page has been archived
[here.](https://web.archive.org/web/20170311124644/http://www.icg.tugraz.at/project/mvp/)
