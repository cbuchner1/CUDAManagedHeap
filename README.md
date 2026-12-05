# Cuda Managed Heap

A heap for CUDA using managed memory space that works for CPU and GPU objects alike.


## About

This is a fork of the ScatterAlloc memory heap that was modernized to also support SM 7.0 and later.
It was modified to live in managed memory (the heap structure itself as well as the blocks it allocates).

This also makes the heap usable from the host, allowing entire objects to reside in managed memory so
they can be freely shared with the GPU, crossing host-device boundaries at will. For this to work, your
objects need to have members decorated with \_\_host\_\_ \_\_device\_\_ and need to provide custom new and delete
allocators that place the objects themselves on the managed heap.

The alloc() and dealloc() members can also be called by host code. System wide atomics are used
in CUDA code to allow the CPU and GPU access the heap concurrently. The host side uses operations
from the \<atomic\> header.

See [PAPER_DIFFERENCES.md](PAPER_DIFFERENCES.md) for where this implementation differs from the
ScatterAlloc paper and which differences were inherited from the HZDR fork.

Known structural, concurrency, performance, and API weaknesses—together with
hardening guidance—are documented in [WEAKNESSES.md](WEAKNESSES.md).


## Possible use cases

* For passing data containers between CPU and GPU in a producer / consumer pattern.

* When unable to determine in advance how much memory would be required to return a result, allocate a container on the GPU and return it with exactly the size required.

* For implementing e.g. STL-like storage containers that work on CPU and GPU alike.

* For applications that need to do a lot of dynamic memory allocations on GPU. ScatterAlloc has very high performance as it is mostly contention free. See the related paper under Resources.

* For applications that like to share heap space between CPU and GPU

## Configuration: page size and minimum chunk size

The page metadata follows the paper's two-level hierarchy: a page has a 32-bit
segment bitmask, and each segment has a 32-bit chunk bitmask. Consequently a page
supports at most **32 segments** and **1024 chunks**, and the page size is tied to
the configured minimum chunk size (`minChunkSize1` in `include/cu_managed/allocator.cuh`).

`CMH_DATA_ALIGNMENT` controls the minimum alignment of chunks and page-based
allocations. Its default is `0x10` (16 bytes). It must be a power of two, and
`CMH_MIN_CHUNK_SIZE` must be a multiple of it. Set it to `0x20` for AVX2 or
`0x40` for AVX-512, together with a matching minimum chunk size:

```cpp
#define CMH_DATA_ALIGNMENT 0x40
#define CMH_MIN_CHUNK_SIZE 0x40
```

All translation units must use the same value. Larger alignment increases the
minimum allocation granularity and internal fragmentation.

The following conditions are checked at compile time:

```cpp
minChunkSize1 >= dataAlignment                 // CMH_DATA_ALIGNMENT, default 16 B
minChunkSize1 % dataAlignment == 0
pagesize % dataAlignment == 0
pagesize >= minChunkSize1
pagesize <= 32 * (32 * minChunkSize1 + sizeof(uint))   // 1024 * c + 128
pagesize <= 128 * 1024                                 // 128 KiB cap
accessblocks > 0
regionsize > 0
wastefactor > 0
dataAlignment is a power of two
```

For a legal page size (at most 128 KiB), the smallest legal minimum chunk
size is therefore

```text
c_min = max(16, round_up_16(ceil((pagesize - 128) / 1024)))
```

| Page size | Minimum `minChunkSize1` | Segments | Chunks/page | Max page (capped at 128 KiB) |
|----------:|------------------------:|---------:|------------:|-----------------------------:|
| 4 KiB     | 16 B                    | 8        | 254         | 16,512 B                      |
| 8 KiB     | 16 B                    | 16       | 508         | 16,512 B                      |
| 16 KiB    | 16 B                    | 32       | 1016        | 16,512 B                      |
| 32 KiB    | 32 B                    | 32       | 1020        | 32,896 B                      |
| 64 KiB    | 64 B                    | 32       | 1022        | 65,664 B                      |
| 128 KiB   | 128 B                   | 32       | 1023        | 131,072 B                     |

The table lists the **smallest** legal chunk size for each legal page size;
larger chunk sizes also compile. The last column is the largest page size that
still fits into 32 segments for that minimum chunk size, capped at 128 KiB. (For
a 128 B minimum the hierarchy alone would allow 131,200 B, but page sizes above
128 KiB are rejected by an additional static assertion.) In particular, 16 KiB
is the largest power-of-two page with a 16 B minimum, and 32 KiB requires at
least a 32 B minimum.

These are hierarchy-legal combinations. The default configuration is
16 KiB/16 B, and the parameterized test suite exercises every page size in the
table. **64 KiB is safe to use with the current code provided
`minChunkSize1` is 64 B.** The earlier 64 KiB/16 B configuration was an
experimental local change (never an upstream page size); it exceeded the
32-segment hierarchy and caused instability. With 64 B minimum chunks, 64 KiB
fits the 32-segment/1024-chunk design and is accepted by the compile-time
checks. It is not the default and quadruples the minimum allocation size.

The default template configuration, the example, and the default test target use
16 KiB pages with a 16 B minimum; the test matrix also builds 4, 8, 32, 64, and
128 KiB configurations. The 16 KiB default is specific to CUDAManagedHeap;
the original TU Graz 1.0.1 code and the HZDR fork defaulted to 4 KiB. To use
32 KiB pages, set `minChunkSize1` to `0x20` and the page size (`HEAPARGS` or the
`cu_managed::Allocator<>` template argument) to `32768`.

### Practical pool constraints

The hierarchy check above only validates page size versus minimum chunk size.
The pool must also be large enough to produce at least one region and at least
one page per block. For a pool of `memsize`, the allocator computes

```text
numregions = memsize / (regionsize * (sizeof(PTE) + pagesize) + sizeof(uint))
numpages   = numregions * regionsize
```

with `sizeof(PTE) == 12` bytes. `regionsize` is the number of pages per metadata
region, and `numpages / accessblocks` must be at least 1.

These pool-dependent constraints cannot be checked at compile time because
`memsize` is a constructor argument. They are enforced at construction instead:
the `cu_managed::Allocator` constructor throws a `CUDA::error` if `numregions == 0` or
`numpages < accessblocks`. If compile-time enforcement is required, `memsize`
would have to become a template parameter.

For the current 8 MB example pool, `regionsize = 16`, and `accessblocks = 8`:

| Page size | Regions | Pages | Pages/block | Unused pool |
|----------:|--------:|------:|------------:|------------:|
| 4 KiB     | 127     | 2032  | 254         | 0.5 %       |
| 8 KiB     | 63      | 1008  | 126         | 1.4 %       |
| 16 KiB    | 31      | 496   | 62          | 3.1 %       |
| 32 KiB    | 15      | 240   | 30          | 6.2 %       |
| 64 KiB    | 7       | 112   | 14          | 12.5 %      |
| 128 KiB   | 3       | 48    | 6           | 25.0 %      |

The "unused pool" comes from the region-granular pool layout: `numregions` is
rounded down, so the tail that is too small for another region is not used. It
grows quickly with larger pages; 128 KiB already leaves 25 % of the 8 MB pool
unused and gives only 48 pages. Within the supported range, increase `memsize` or
reduce `regionsize` if that matters; reducing `regionsize` also increases the
number of regions/pages but adds more region counters. Page sizes above 128 KiB
are not supported.

Other practical points:

* `minChunkSize1` is a single compile-time constant, so it applies to every
  `cu_managed::Allocator` instantiation in the translation unit. If different heaps need
  different minimum chunk sizes, it should be promoted to a template parameter.
* Raising the minimum chunk increases internal fragmentation: at 32 KiB/32 B a
  4-byte allocation consumes 32 B; at 64 KiB/64 B it consumes 64 B.
* The compile-time check rejects illegal pairs. For example, 32 KiB with the
  default 16 B minimum fails with a `pagesize is too large for the configured
  minChunkSize1` static assertion.
* If the paper's region-inside-superblock geometry is required, choose
  `pagesize`, `accessblocks`, and `regionsize` such that the pages per block are
  a multiple of `regionsize`. The 8 MB example is not aligned: 16 KiB pages give
  62 pages/block and 64 KiB pages give 14, while `regionsize = 16`.






### Arena capacity and lazy page initialization

The constructor now takes an initial size and an upper arena size:

```cpp
cu_managed::Allocator<HEAPARGS> heap(initialBytes, maxArenaBytes);
```

A `maxArenaBytes` of zero means `maxArenaBytes == initialBytes`, preserving the
old single-size behavior. Page-based allocations grow the active range by at
least their required number of pages, so one large allocation can span several
default growth quanta; growth remains bounded by `_maxpages`.

The managed arena reserves `maxArenaBytes`, while only the pages corresponding
to `initialBytes` are active at construction.

The active-page map is a simple high-water mark, `_numpages`; `_maxpages` is the
fixed arena limit. Pages `[0, _numpages)` are active, and pages
`[_numpages, _maxpages)` are reserved. PTE and region metadata for the whole
arena is zeroed eagerly at construction, so growth only advances the
high-water mark. Growth is contiguous, so no separate page bitmap is needed.

Page data and hierarchy mask areas are deliberately **not** initialized during
construction. A newly activated page has `_ptes[p].chunksize == 0`; the first
chunked allocation takes the page's count lock, calls `PAGE::init()` for that
page only, publishes the chunk size, and then allocates the chunk. Page-based
allocations use the page data directly. `PAGE::init()` clears the hierarchy-mask
tail of the page, not the user data; allocated page memory remains
uninitialized, as with ordinary `new`. This avoids touching every page in a
large arena and leaves the physical backing to the managed-memory first-touch
behavior.

`grow()` activates the next quantum on the host. Device allocations also grow
the active range automatically when an allocation cannot find room. Growth
publishes the new `_numpages` high-water mark with a system fence; because PTE
and region metadata was pre-zeroed, growth does not need a per-page metadata
loop. Page data is still left untouched. The arena is a hard upper bound: once
`_numpages == _maxpages`, allocation returns `nullptr`.
A larger heap requires multiple blocks or a larger arena.

Relevant tests are `ArenaLazyGrowth`, `ArenaDeviceGrowth`,
`ArenaLargePageAllocationGrowth`, and `ArenaValidation`.

Note that lazy physical backing is not an API guarantee of
`cudaMallocManaged`: on systems with concurrent managed access the driver *may*
populate pages on access, but may also make other placement decisions. The
implementation avoids touching unused pages; it does not claim a hard
physical-allocation promise. CUDA VMM (`cuMemAddressReserve`/`cuMemMap`) can
provide a strict reserve-then-map discipline, but is pinned memory rather than
managed memory.


## Testing

The test suite is built from `tests/test_managedheap.cu`. Each heap configuration
is a separate executable, so the compile-time page size and minimum chunk size
remain part of the tested binary rather than being hidden behind a runtime
parameter. `tests/test_managedheap.cu` uses `HEAPARGS`/`CMH_TEST_*` compile
definitions and `CMH_MIN_CHUNK_SIZE`; CMake supplies them for every target.

There are 17 configurations and 23 tests per configuration (391 CTest cases), plus five managed-object tests and three alignment tests (399 total):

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
  device, including host/device cross-deletion, arrays, and `make_managed`
* 32-byte chunk and page-based allocation alignment via `CMH_DATA_ALIGNMENT`

The randomized churn test found a real page-reset race: a failed allocation
probe could keep the page count above zero while the last chunk was freed, and a
page reset could expose `chunksize == 0` while its lock was held. The page was
then left empty but still formatted. The fix is in
`include/cu_managed/allocator.cuh` (`resetPageIfEmpty` and the failed-probe/free paths), and
`RandomChurnOnDevice` is the regression test.

### Running the unit tests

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

A targeted Compute Sanitizer run over the edge, churn, partial-warp, and arena
growth tests (16 KiB, 64 KiB, and 128 KiB configurations) reports zero memory
errors:

```sh
compute-sanitizer --tool memcheck --error-exitcode=1 \
  ./build/test_managedheap \
  --gtest_filter='ManagedHeapTest.EdgeSizesAlignmentAndPatterns:ManagedHeapTest.RandomChurnOnDevice:ManagedHeapTest.CoalescingPartialWarp'
```

### Compiler configurations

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

## Using cu_managed as a dependency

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

## Managed objects

`<cu_managed/object.cuh>` provides a base class for objects that should use the
global managed heap through inherited class-specific allocation functions:

```cpp
#include <cu_managed/object.cuh>

class Matrix : public cu_managed::Object
{
public:
    __host__ __device__ Matrix(int rows, int cols);
    __host__ __device__ ~Matrix();
};

cu_managed::initHeap();
Matrix* matrix = new Matrix(64, 64);  // host or device code
delete matrix;
```

For a target that compiles device code using `object.cuh`, use:

```cmake
cu_managed_object(my_app)
```

The helper enables RDC/device linking and the Clang offload tool check. The
`Object` base does not install global device `new`/`delete`; only derived
class-specific allocation is redirected. Host and device allocation,
cross-deletion, scalar `new`/`delete`, and `new[]`/`delete[]` are supported.
`initHeap()` must run before either host or device construction.

`Object` has a protected, non-virtual destructor, so objects must be deleted
through their concrete type; deleting through an `Object*` is intentionally
rejected. A derived destructor must be accessible (the example declares a
public one). Allocation alignment follows the configured heap alignment
(`CMH_DATA_ALIGNMENT`, default 16 bytes).

For host-side temporary objects, `make_managed()` constructs the object in the
global managed heap and returns an owning `std::unique_ptr`:

```cpp
auto matrix = cu_managed::make_managed<Matrix>(64, 64);
kernel<<<1, 1>>>(matrix.get());
cudaDeviceSynchronize();  // matrix must outlive the kernel
```

`make_managed()` is host-only and requires `initHeap()`.

A dedicated helper example is
[`examples/cudamanagedheap_make_managed.cu`](examples/cudamanagedheap_make_managed.cu):

```sh
cmake --build --preset nvcc --target cudamanagedheap_make_managed
./build/nvcc/cudamanagedheap_make_managed

cmake --build --preset clang --target cudamanagedheap_make_managed
./build/clang/cudamanagedheap_make_managed
```

The complete inheritance example is
[`examples/cudamanagedheap_object.cu`](examples/cudamanagedheap_object.cu):

```sh
cmake --build --preset nvcc --target cudamanagedheap_object
./build/nvcc/cudamanagedheap_object

cmake --build --preset clang --target cudamanagedheap_object
./build/clang/cudamanagedheap_object
```

## Global device `new`/`delete` example

[include/cu_managed/heap.cuh](include/cu_managed/heap.cuh)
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
[examples/cudamanagedheap_newdelete_config.cuh](examples/cudamanagedheap_newdelete_config.cuh):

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

All TUs must use the same `CMH_MIN_CHUNK_SIZE` and
`CMH_NEWDELETE_HEAPARGS` settings and the same
`CMH_DO_NOT_REPLACE_HEAP` value. `cu_managed::initHeap()` must be called
before any kernel uses `new`/`delete`.

## Additional Notes

The original TU Graz test and benchmarking suite is not available; the
parameterized suite described above is the current correctness and stress test
set for this fork.

The C++ compiler must be clang 20 or newer. The CUDA compiler can be clang 20+
or nvcc; both are exercised by the `clang` and `nvcc` presets. The tested nvcc
is CUDA 12.9, which supports C++20 (not C++23). A plain configure defaults to
clang; use the presets (or pass `CMAKE_CUDA_COMPILER` explicitly) to choose nvcc.


## Possible Future Improvements

* support for multiple allocation arenas depending on e.g. the allocation size.

* Extending the stress tests to longer randomized runs and optional host-only builds.


## Resources

An archived copy of the research paper behind ScatterAlloc is found
[here.](https://web.archive.org/web/20160201114513/http://www.icg.tugraz.at/Members/steinber/scatteralloc-1)

The MVP project web page has been archived
[here.](https://web.archive.org/web/20170311124644/http://www.icg.tugraz.at/project/mvp/)
