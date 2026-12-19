# Arena Internals

The constructor now takes an initial size and an upper arena size:

```cpp
auto* heap = cu_managed::AllocatorFor<MyHeapConfig>::create(
    initialBytes, maxArenaBytes);
// ...
delete heap;
```

The heap object must live in managed memory: its constructor passes `this` to
the device initialization kernel, so a plain stack or host-heap object is not
device-accessible. `ManagedHeap::create()` allocates the object with
`cudaMallocManaged()` through the class-specific `operator new`; the
constructor is private so a stack or ordinary host-heap object cannot be
created by accident. See
[`examples/local_heap/main.cu`](../examples/local_heap/main.cu). The example is
a CUDA translation unit: local heaps are created with `ManagedHeap::create()`,
which plain C++ consumers cannot compile.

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
page only, publishes the chunk size, and then allocates the chunk. Reservations
on an already formatted page use a CAS loop against the count rather than a
blind `atomicAdd`, so a concurrent page format/reset (which uses the count as
a lock) cannot lose a reservation. Page-based allocations use the page data
directly. `PAGE::init()` clears the hierarchy-mask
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

---

[Back to README](https://github.com/cbuchner1/CUDAManagedHeap/blob/master/README.md)
