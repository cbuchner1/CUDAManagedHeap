# Heap Configuration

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

## Practical pool constraints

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

---

[Back to README](../README.md)
