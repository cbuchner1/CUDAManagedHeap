# Testing

The test suite is built from `tests/test_managedheap.cu`. Each heap configuration
is a separate executable, so the compile-time page size and minimum chunk size
remain part of the tested binary rather than being hidden behind a runtime
parameter. `tests/test_managedheap.cu` reads the per-target generated `cu_managed::heap_config`; CMake calls `cu_managed_configure()` for every configuration.

There are 17 configurations and 25 tests per configuration (425 CTest cases), plus nine managed-object tests, three alignment tests, five device array new/delete tests, eight global-heap tests, four local-heap tests, five host-only API tests, one CUDA error-helper test, four host-fallback object tests, one `cu_managed_main` example test, three large-allocation tests, one link-time configuration identity test, and one install-tree consumer test covering default, non-default, and large configurations, three STL allocator tests, one STL-allocator example test, thirteen managed smart-pointer tests, six managed smart-pointer example tests, six system-mutex tests, one memory-helper test, five array-pointer tests, one raw-array alignment test, four system-atomic tests, one negative compile test, and two memory/synchronization example tests (512 total):

* page sizes 4, 8, 16, 32, 64, and 128 KiB (with legal minimum chunks)
* coalescing enabled and disabled
* `resetfreedpages` enabled and disabled
* `accessblocks` 1, 8, and 16
* `regionsize` 4, 16, and 32
* `wastefactor` 1 and 2, including the extreme `accessblocks=1, wastefactor=1`
  combinations

The tests cover:

* edge sizes from 1 byte through multi-page allocations, alignment, duplicate
  pointers, and byte-pattern overlap checks
* zero-size allocations, `dealloc(nullptr)`, and oversized-allocation failure
* pool exhaustion and reuse
* page reset, chunk-size reuse, and internal PTE/region invariants
* host-to-device and device-to-host cross-free, including coalesced sub-chunks
* partial-warp/divergent coalescing
* concurrent host and GPU allocation/free, multiple CUDA streams, randomized
  device churn, multi-thread host stress, and concurrent page-based allocations
* constructor validation for undersized pools and excessive access blocks
* arena growth with an upper bound, lazy page initialization, automatic
  host/device growth, single large page-based allocations that span multiple
  growth quanta, and max-size failure
* managed objects allocated with class-specific `new`/`delete` on host and
  device, including host/device cross-deletion, arrays, and `make`
* 32-byte chunk and page-based allocation alignment via `heap_config::dataAlignment`

The randomized churn test found a real page-reset race: a failed allocation
probe could keep the page count above zero while the last chunk was freed, and a
page reset could expose `chunksize == 0` while its lock was held. The page was
then left empty but still formatted. The fix is in
`include/cu_managed/allocator.cuh` (`resetPageIfEmpty` and the failed-probe/free paths), and
`RandomChurnOnDevice` is the regression test.

## Running the unit tests

GPU tests are marked with a `gpu` resource lock and `RUN_SERIAL`, so CTest runs
them one at a time. Choose `CPUS`, `JOBS`, and `TEST_CPU_THREADS` for the machine
or power budget; there is no built-in upper limit beyond the active affinity
mask. For a low-power run, put the build and tests under a smaller cpuset and
cap the test threads explicitly:

```sh
taskset -c "${CPUS:?set CPUS}" env CMAKE_BUILD_PARALLEL_LEVEL="${JOBS:?set JOBS}" \
  cmake --build build -j"${JOBS:?set JOBS}"
taskset -c "${CPUS:?set CPUS}" env CMH_TEST_CPU_THREADS="${TEST_CPU_THREADS:?set TEST_CPU_THREADS}" \
  ctest --test-dir build --output-on-failure
```

The tests default to the number of CPUs in the active affinity mask (for
example, a `taskset`/cpuset mask), not the total machine CPU count.
`CMH_TEST_CPU_THREADS=N` caps the total number of test CPU threads, including
the GoogleTest main thread; `N=1` makes the stress tests run on the main thread
only. The GPU is still used by the CUDA tests.

## Stress tier

The default suite contains deterministic stress cases, but the opt-in stress
tier raises `CMH_TEST_ITERATIONS` and runs the heavier concurrent allocation,
host-multithread, and device-churn cases in a dedicated `stress`-labelled
target:

```sh
cmake --preset nvcc -DCUDAMANAGEDHEAP_BUILD_STRESS_TESTS=ON
cmake --build --preset nvcc --target test_managedheap_stress
ctest --preset nvcc -L stress --output-on-failure
```

The stress target selects `StressRandomAllocFree`, `HostMultiThreadStress`,
`RandomChurnOnDevice`, `ConcurrentLargeAllocations`,
`ConcurrentHostDeviceAllocFree`, and `ConcurrentDeviceStreams`.

## Sanitizer tier

When `compute-sanitizer` is available alongside the configured CUDA compiler,
CMake defines the developer target `cu_managed_check_sanitizers`. It runs each
test binary under `compute-sanitizer --tool memcheck` and fails on a memory
error:

```sh
cmake --build --preset nvcc --target cu_managed_check_sanitizers
```

The target is opt-in and not part of the default CTest run; a complete memcheck
run is much slower than the normal suite. If the stress tier is enabled, its
binary is included as well.

A matching `cu_managed_check_racecheck` target runs the same binaries under
`compute-sanitizer --tool racecheck --racecheck-report hazard`:

```sh
cmake --build --preset nvcc --target cu_managed_check_racecheck
```

Racecheck is primarily a shared-memory hazard check; it is complementary to the
host/device stress tests and is not a replacement for them.

## CPU compiler sanitizers

For a separate host-only AddressSanitizer/UndefinedBehaviorSanitizer build,
configure with `CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS=ON`. In the standalone
host-only package this instruments the CPU smoke test:

```sh
cmake -S host -B build/host-sanitize \
  -DCUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS=ON
cmake --build build/host-sanitize
ctest --test-dir build/host-sanitize
```

In the top-level CUDA build the option instruments the CPU-oriented host test
targets (`test_host_api`, `test_stl_allocator_cpu`, `test_raw_array_alignment`).
It requires GCC or Clang and is distinct from the run-time Valgrind memcheck
target below and the CUDA compute-sanitizer targets.

## CPU Valgrind tier

For CPU-only host coverage, when `valgrind` is available CMake defines an
opt-in target that runs the host test binaries under Valgrind memcheck:

```sh
cmake --build --preset nvcc --target cu_managed_check_cpu_memcheck
```

In the top-level CUDA build it covers the CPU-oriented host test targets; in
the standalone host-only package build it covers `cu_managed_host_smoke`. The
target fails on definite leaks or memory errors and is not part of the default
CTest run.

## CMake options and dependencies

When CUDAManagedHeap is the top-level project, tests and examples are
controlled by:

- `CUDAMANAGEDHEAP_BUILD_TESTS` — defaults to `${BUILD_TESTING}`;
- `CUDAMANAGEDHEAP_BUILD_EXAMPLES` — defaults to `ON`;
- `CUDAMANAGEDHEAP_BUILD_STRESS_TESTS` — defaults to `OFF`.

Tests and examples are not added when CUDAManagedHeap is included through
`add_subdirectory()`; that path exposes only the library, install, and package
rules. GoogleTest v1.18.0 is fetched by URL with a pinned SHA-256 hash, and
GoogleMock is disabled because the tests use only GoogleTest.

## Compiler configurations

The repository has two CMake presets, each with its own build directory:

```sh
# Clang 20+ as both the C++ and CUDA compiler, C++20
cmake --preset clang
cmake --build --preset clang
ctest --preset clang --output-on-failure

# Clang C++20 host code with nvcc as the CUDA compiler
cmake --preset nvcc
cmake --build --preset nvcc
ctest --preset nvcc --output-on-failure
```

The build directories are `build/clang` and `build/nvcc`. The `nvcc` preset uses
`g++` as nvcc's host compiler; adjust `CMAKE_CUDA_HOST_COMPILER` in
`CMakePresets.json` if a different host compiler is required. Both
configurations use C++20 because the tested CUDA 12.9 nvcc supports up to
`-std=c++20`.

A plain configure without a preset defaults to clang:

```sh
cmake -S . -B build
cmake --build build -j"${JOBS:?set JOBS}"
ctest --test-dir build --output-on-failure
```

## CI and hosted runners

The GitHub-hosted runners do not have a GPU, so the CUDA test suite and
`compute-sanitizer` tiers run on a GPU workstation or a self-hosted GPU runner.
The repository's GitHub Actions workflows cover documentation generation via
Sphinx and Doxygen, documentation link checking, and DCO sign-off. A host-only
test run (`CUDA_VISIBLE_DEVICES="" ctest ...`) still exercises the host fallback
paths and cleanly skips device-only cases.

---

[Back to README](https://github.com/cbuchner1/CUDAManagedHeap/blob/master/README.md)
