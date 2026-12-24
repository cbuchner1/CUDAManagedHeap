# CMake Integration

The installable interface targets are:

```text
cu_managed::library     # library-facing headers (memory, Object, atomics, allocator)
cu_managed::runtime     # library plus application headers (heap.cuh, launch, main)
cu_managed_host::host_only  # CPU-only host-fallback package (no CUDA)
```

Use it from a parent project:

```cmake
add_subdirectory(external/CUDAManagedHeap)
# or: find_package(cu_managed 0.7.2 EXACT CONFIG REQUIRED)
```

When added as a subdirectory, CUDAManagedHeap does not build its tests or
examples. In a top-level checkout, use `CUDAMANAGEDHEAP_BUILD_TESTS`,
`CUDAMANAGEDHEAP_BUILD_EXAMPLES`, and `CUDAMANAGEDHEAP_BUILD_STRESS_TESTS` to
control them.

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
    REPLACE_DEVICE_NEW_DELETE ON
    LARGE_ALLOCATIONS ON
    MAX_POOL_PERCENT 50)
```

The generated header defines `cu_managed::runtime_config : DefaultHeapConfig`.
Without a call, the installed default header aliases `heap_config` to
`DefaultHeapConfig`. Keeping the configuration in one generated header replaces
the old `CMH_NEWDELETE_HEAPARGS`/`CMH_MIN_CHUNK_SIZE`/`CMH_DATA_ALIGNMENT`
macros.

`REPLACE_DEVICE_NEW_DELETE` is recorded in both the generated config and
`CU_MANAGED_REPLACE_DEVICE_NEW_DELETE`. It is the only switch for device
`new`/`delete` replacement; there is no per-TU override.

## Link-time configuration identity

Each generated `heap_config.hpp` defines `CU_MANAGED_CONFIG_ID` and references a
configuration-specific anchor symbol. `cu_managed_configure()` creates an
anchor object for that configuration and links it into final executables and
shared/module libraries. Static and object libraries only carry the reference.

Consequences:

- two different configurations in one final link fail at link time (undefined
  configuration anchor or duplicate common anchor) instead of silently mixing
  heap layouts;
- all final targets in a device link should call `cu_managed_configure()` with
  the same configuration as the libraries they consume;
- the check is strongest for static/object libraries and executable/shared
  targets built through these CMake helpers. A shared-library boundary or a
  target that never calls `cu_managed_configure()` falls back to the runtime
  signature check in `initHeap()`.

Scope limitations:

- The check only covers targets that call `cu_managed_configure()`. A target
  that includes the installed default header is outside the anchor mechanism
  and must still match at runtime.
- Static and object libraries only carry a reference. The anchor is linked by
  final executables and shared/module libraries, so a configuration mismatch
  is normally reported as an undefined configuration symbol; if both anchor
  objects are pulled into one link, it is reported as a duplicate common
  symbol instead.
- A shared-library boundary is not fully checked for mismatched
  configurations at link time. The same-configuration shared-library anchor is
  tested; crossing a DSO boundary with different configurations still relies on
  the runtime signature in `initHeap()`.
- Numeric configuration values are normalized before hashing, so `0x10` and
  `16` produce the same identity. Boolean values are canonicalized to 1/0 as
  well.
- The host API has no precompiled target. `cu_managed_enable_host_api()`
  compiles the implementation with the target's generated configuration.
- A program that never calls `initHeap()` cannot be checked by the runtime
  signature.

Targets that only include the installed default header are not part of the
link-time identity and must still match at runtime.

## Public headers and configuration propagation

`cu_managed_configure(target)` publishes the generated configuration directory
as a `PUBLIC` include directory. A library whose public headers include
`<cu_managed/host.hpp>` or `<cu_managed/heap_config.hpp>` therefore propagates
its generated configuration to downstream targets.

- If the downstream target does not call `cu_managed_configure()`, it uses the
  library's published configuration.
- If it does call `cu_managed_configure()`, its own `BEFORE PRIVATE` generated
  directory wins. A mismatched configuration is then rejected by the
  configuration-specific link anchor.
- A public library that exposes managed headers should link
  `cu_managed::library` publicly so the headers and include paths propagate.
  `cu_managed::runtime` is the application-level opt-in for global device
  `new`/`delete` and should not be propagated as a library dependency.
- The target property `CU_MANAGED_CONFIG_ID` records the canonical identity for
  CMake-side diagnostics.

The link-time anchor is the required identity check; there is no silent
fallback to a default configuration for a configured target.

### Scope of the host-only API

`<cu_managed/host.hpp>` and `cu_managed::host` operate on the **global** heap
only. They do not expose `ManagedHeap<...>` or a local-heap factory.

Creating and using a local heap requires a CUDA translation unit because the
allocator class and `ManagedHeap::create()` are CUDA code. The supported pattern
is:

- CUDA translation unit: create the local heap and pass its typed pointer to
  kernels, or use `<cu_managed/global_heap.cuh>` and the `*_on` helpers.
- Plain C++ translation unit: use `cu_managed::host` for the global heap.
- If a plain C++ component must drive a local heap, add a CUDA-side bridge or
  factory; none is currently provided.

`LARGE_ALLOCATIONS` is on by default. It widens the PTE chunk-size field to
64 bits and enables single allocations above 4 GiB. Disabling it saves four
bytes per PTE and uses 32-bit page-based atomics, but limits single allocations
to at most 4 GiB.

## Choosing the heap integration

For the global device `new`/`delete` replacement:

```cmake
cu_managed_enable_global_heap(my_app)
```

This links `cu_managed::runtime`, enables relocatable device code/device
linking, and makes the application headers available. The application opts
into the replacement by including `<cu_managed/heap.cuh>`.

For managed objects that only need class-specific allocation:

```cmake
cu_managed_enable_managed_objects(my_app)
```

For plain C++ translation units, configure the target first and then compile
the host API with that target's configuration:

```cmake
cu_managed_configure(my_app ...)
cu_managed_enable_host_api(my_app)
```

`cu_managed_enable_host_api()` requires `cu_managed_configure()` on the same
target. There is no fallback to a precompiled default host library: the host
implementation is compiled with the target's generated `heap_config`.

This provides `<cu_managed/host.hpp>` with `host::initHeap`,
`host::allocate`/`deallocate`, `host::allocate_array`/`deallocate_array`, and
`host::make`.

The source is plain C++: it can be compiled by g++/clang++ without CUDA
compilation. The **link still requires CUDA**: the host implementation is
CUDA code linked with `CUDA::cudart`, and CMake performs the device-link step
for the final target. This is not a CUDA-free binary API; it only
removes the need for CUDA-specific source code and project-specific heap
facades.

This links `cu_managed::library` and enables RDC/device linking without the
global replacement. It does not expose the application headers.

Use `<cu_managed/allocator.cuh>` for explicit allocator use:

```cpp
#include <cu_managed/allocator.cuh>  // cu_managed::AllocatorFor<...>
```

Use `<cu_managed/heap.cuh>` for global device `new`/`delete`:

```cpp
#include <cu_managed/heap.cuh>
```

Set `REPLACE_DEVICE_NEW_DELETE OFF` in `cu_managed_configure()` to include the
heap API without installing the replacements. Prefer
`<cu_managed/allocator.cuh>` when only the allocator is needed.

Set `CMAKE_CUDA_ARCHITECTURES` to a supported architecture (for example `70`);
the heap uses system-scope atomics, so very old architectures are not suitable.
Both the C++ and CUDA standards should be at least C++20.

## Host-only package

For a target that must build without the CUDA toolkit, the standalone
`cu_managed_host` package provides `cu_managed_host::host_only`:

```cmake
find_package(cu_managed_host 0.7.2 EXACT CONFIG REQUIRED)
target_link_libraries(my_host_app PRIVATE cu_managed_host::host_only)
```

The target defines `CU_MANAGED_HOST_ONLY=1`, uses only C++20, and links no CUDA
runtime or device-link step. It implements the host fallback for `Object`,
`managed_raw_array`, `stl_allocator`, host allocation, and lifetime helpers.
Strict managed allocation (`host::allocate`, `host::allocate_array`,
smart-pointer construction) fails because no managed heap exists; host fallback
continues to work. `host::available()` and `host::heapInitialized()` are always
false.

The package is also available as a standalone project:

```sh
cmake -S host -B build/host -DCMAKE_BUILD_TYPE=Release
cmake --build build/host
ctest --test-dir build/host --output-on-failure
cmake --install build/host --prefix /path/to/prefix
```

`cu_managed_host` has no CUDAToolkit dependency. It installs a curated
host-only header set under `include/cu_managed_host/cu_managed/` (CUDA headers
and application headers are intentionally absent), the
`cu_managed_host::host_only` target, and a compact host-only test.

## Installation and package compatibility

```sh
cmake --install build/nvcc --prefix /path/to/prefix
# then:
find_package(cu_managed 0.7.2 EXACT CONFIG REQUIRED)
```

The install tree contains `include/cu_managed/` (library headers),
`include/cu_managed_application/cu_managed/` (application headers),
`include/cu_managed_host/cu_managed/` (curated host-only headers),
`lib/cmake/cu_managed/`, and the host-only package under
`lib/cmake/cu_managed_host/`. The package
version file uses `ExactVersion`: heap configuration and host ABI are
compile-time properties, and the default layout has changed across releases.
Consumers should request the exact release they were built against.

For side-by-side installations, configure with
`-DCUDAMANAGEDHEAP_VERSIONED_INSTALL=ON`. Headers and package directories are
then installed under version-specific paths such as
`include/cu_managed-0.7.2/`,
`include/cu_managed_application-0.7.2/`,
`include/cu_managed_host-0.7.2/`, and `lib/cmake/cu_managed-0.7.2/` (and
`lib/cmake/cu_managed_host-0.7.2/`). Set `CMAKE_PREFIX_PATH` to the chosen
prefix. Two versions must not be linked into the same target/device link:
their CMake target names are intentionally the same. Use separate build trees
or one selected version per build.

The install tree also contains `lib/cmake/cu_managed/`, including
`cu_managedHelpers.cmake` and the configuration-header template. The implementation class is
`cu_managed::detail::ManagedHeap`; the public aliases are
`cu_managed::Allocator` and `cu_managed::AllocatorFor`.

---

[Back to README](https://github.com/cbuchner1/CUDAManagedHeap/blob/master/README.md)
