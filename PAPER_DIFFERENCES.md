# Differences from the ScatterAlloc Paper

This document compares the implementation in `include/cu_managed/allocator.cuh` with the
ScatterAlloc paper and identifies where the differences came from:

- the **paper** (TU Graz, 2012),
- the **original TU Graz 1.0.1 code release**, which is already not identical to
  the paper,
- the **HZDR fork** (`ComputationalRadiationPhysics/scatteralloc`), and
- **CUDAManagedHeap** (this fork).

The important distinction is that most algorithmic differences from the paper
were already present in the original TU Graz 1.0.1 code. The HZDR fork mainly
backported bug fixes; it did not redesign the allocator. CUDAManagedHeap then
added managed memory, host-callable allocation, system-scope atomics and later
configuration/safety fixes.

## References

- Paper: Markus Steinberger, Michael Kenzel, Bernhard Kainz, Dieter Schmalstieg,
  *ScatterAlloc: Massively Parallel Dynamic Memory Allocation for the GPU*,
  InPar 2012, DOI [10.1109/InPar.2012.6339604](https://doi.org/10.1109/InPar.2012.6339604).
- HZDR fork: [ComputationalRadiationPhysics/scatteralloc](https://github.com/ComputationalRadiationPhysics/scatteralloc).
  Its `master` tip used as the fork point here is commit `9267313` (2016); the
  fork itself dates from 2014.
- Original TU Graz release: the [`tugraz` branch / `1.0.1` tag](https://github.com/ComputationalRadiationPhysics/scatteralloc/tree/tugraz)
  of the same repository (`7aa00b9`, “Add 1.0.1 release from tugraz.at”).
- Current implementation: [`include/cu_managed/allocator.cuh`](include/cu_managed/allocator.cuh).

## Attribution key

| Label | Meaning |
|---|---|
| **Paper** | Design and pseudocode described in the 2012 paper |
| **TU Graz 1.0.1** | The released code from TU Graz, before the HZDR fixes |
| **HZDR** | Changes in the HZDR fork on top of TU Graz 1.0.1 |
| **CMH** | Changes specific to CUDAManagedHeap |

## Where the implementation differs

| Topic | Paper | Current implementation | First present in |
|---|---|---|---|
| Memory organisation | Equal-sized superblocks, possibly scattered in memory and linked in a list; memory can be added at run time | One contiguous `cudaMallocManaged` pool, partitioned into `accessblocks` blocks; no list and no dynamic growth | TU Graz 1.0.1 (single pool); CMH changes it to managed memory |
| Region metadata | Regions inside each superblock; a region counts full pages; skip at 90 % full | Regions are indexed globally by `page / regionsize`; skip at 75 %; the counter is bumped after a failed region scan and reset to 0 when a page falls below half-full | TU Graz 1.0.1 |
| Region skip step | `p = (region + 1) * regionsize` | `ptetry += regionsize`, which keeps the offset into the next region | TU Graz 1.0.1 |
| Active superblock | Pointer advances to the next superblock; non-active superblocks are reactivated probabilistically, weighted by fill level | `_firstfreeblock` is set to the block just scanned (`b`, not `b + 1`); freeing to half-full does a deterministic `atomicMin` | TU Graz 1.0.1 |
| Large requests | Sent to superblocks deliberately reserved for large allocations; conflicting reservations are rolled back and the search restarted | No reserved block; search backwards from `_firstFreePageBased` across the whole heap under a global spinlock | TU Graz 1.0.1 |
| Warp coalescing | Not described; only hashing makes warp allocations likely to be adjacent | Warp-aggregated allocation (`XMallocSIMD`-style) with a sub-chunk counter; enabled by default | TU Graz 1.0.1 |
| Page reset | A page is always re-split when it becomes empty | Controlled by `resetfreedpages`; `DeviceHeap`/`ManagedHeap` default to `false`, while the example and unit tests use `true` | TU Graz 1.0.1 |
| Hash function | `(S_requested * kS + mp * kmp) mod SP` | Adds a warp-dependent term, including a relative offset term | TU Graz 1.0.1 |
| Exact page-sized request | Large-request path is described for requests *bigger* than a page | Chunked path applies only to `bytes < pagesize`; `bytes == pagesize` goes through the page-based path | TU Graz 1.0.1 |
| Page size | Evaluation uses 4 KiB pages and 8 MiB superblocks | 4 KiB in TU Graz 1.0.1/HZDR; 16 KiB current default. 64 KiB/16 B was an experimental local change in CUDAManagedHeap, never an official/upstream page size, and caused instability by exceeding the 32-segment hierarchy. 64 KiB is now safe with a 64 B minimum chunk (32 segments, 1022 chunks). | 4 KiB upstream; 16 KiB CMH default; 64 KiB optional CMH configuration (requires 64 B minimum) |
| Memory space and atomics | Device global memory and device-scope atomics | Heap object and pool live in managed memory; device accesses use `*_system` atomics and system fences; host accesses use `std::atomic_ref` | CMH |
| Host API | Device-side allocation only | `alloc()`/`dealloc()` are `__host__ __device__`; host and device can use the same heap | CMH |
| Warp synchronization | No Volta-specific treatment | `__syncwarp`, `__activemask` and `__ballot_sync` in the coalescing path and `warp_serial` | CMH |
| Hierarchy safety | 32-bit page-usage bitmask and up to 32 secondary bitfields; at most 1024 chunks per page | Same structure, plus explicit static checks for page/min-chunk size, a 128 KiB page cap, 32-safe `nextspot`, full mask-area clearing on reset, and a configurable minimum-chunk allocation window | CMH (recent fixes) |
| Available-space APIs | Not part of the allocator description | `getAvailableSlots()` and `getAvailableBytes()` host APIs | Slots: HZDR (`getAvailableSlotsHost`); bytes: CMH |

## What was inherited from the HZDR fork

The HZDR fork is a clone of the TU Graz 1.0.1 release with a small set of
backported bug fixes and build/readme changes, not an algorithm redesign. The
current code inherits these HZDR changes:

- region-initialization fix (`2c12146`),
- wrong counter values fix (`5281fc8`),
- PTE bitmask fixes (`161b47a`, `d786919`),
- `getAvailableSlotsHost` (`36a16f0`),
- the associated merges (`eca2731`, `c54c366`, `d786919`, `bc4ff5e`),
- the 2016 README tip (`9267313`), which is the direct parent of the first
  CUDAManagedHeap fork commit.

HZDR did **not** introduce the differences that are most visible relative to the
paper: warp coalescing, the 75 % region threshold, the failed-scan region bump,
the half-full region reset, the `_firstfreeblock` behaviour, the warp term in
the hash, or the `resetfreedpages` default. Those are already present in the
pristine TU Graz 1.0.1 code.

## Differences already present in TU Graz 1.0.1

These are the main paper-versus-code differences that should not be attributed
to HZDR or to CUDAManagedHeap:

- region threshold 75 % instead of 90 %,
- region counter bumped after an unsuccessful region scan rather than when a
  page fills,
- region counter zeroed when a page falls below half-full rather than
  decremented when a full page is freed,
- `_firstfreeblock` set to the scanned block `b`, not the next block,
- no superblock list and no dedicated large-request superblock,
- backward whole-heap search with a mutex for large requests,
- warp coalescing enabled by default,
- `resetfreedpages = false` in `DeviceHeap`/`ManagedHeap`,
- warp-dependent term added to the hash,
- `ptetry += regionsize` in the region-skip path,
- `bytes == pagesize` treated as page-based.

In other words, the paper describes the design intent; the released code was
already an implementation with its own heuristics and extensions.

## Changes specific to CUDAManagedHeap

- The heap object and the page pool are in `cudaMallocManaged` memory.
- Device-side metadata accesses use system-scope atomics/fences so host and
  device can operate concurrently.
- `alloc()`/`dealloc()` are callable from host code.
- Volta-safe warp synchronization was added to the coalescing path.
- The page size was briefly raised to 64 KiB with a 16 B minimum in a local
  experiment. That configuration exceeded the 32-segment hierarchy and caused
  instability; it was never an official/upstream page size. The current default
  is 16 KiB. **The 4 KiB → 16 KiB default change is specific to
  CUDAManagedHeap**; TU Graz 1.0.1 and HZDR both default to 4 KiB. 64 KiB is now
  a safe optional configuration when `minChunkSize1` is at least 64 B; it is not
  the default.
- Recent safety/configuration changes:
  - 32-spot-safe `nextspot`,
  - full hierarchy mask clearing in `PAGE::init`,
  - minimum-chunk lower bound in the allocation window,
  - compile-time page/min-chunk checks and the 128 KiB cap,
  - runtime pool-size validation,
  - `getAvailableBytes()`.

The example and unit-test configuration use `resetfreedpages = true` and
`use_coalescing = true`; the class defaults are `false` and `true`,
respectively. See [`README.md`](README.md#configuration-page-size-and-minimum-chunk-size)
for the current page-size/minimum-chunk limits and pool constraints.

## How to read the paper against this code

- Sections 5.2, 5.3, 6.1 and 6.2 are still a good guide to pages, chunks,
  bitfields, hashing, `tryUsePage` and the direct allocation/free path.
- Section 5.1's linked list of superblocks, Section 5.4's region/pages
  bookkeeping and Section 6.3's dedicated large-request superblock describe the
  design, but not the exact code in this fork.
- The coalescing path has no counterpart in the paper; it is the
  `use_coalescing = true` path inherited from TU Graz 1.0.1.
- For current configuration limits, trust the static assertions and
  [`README.md`](README.md#configuration-page-size-and-minimum-chunk-size), not
  the paper's 4 KiB evaluation setup.
