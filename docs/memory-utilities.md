# Lifetime, raw allocation, and arrays

`<cu_managed/memory>` contains the lifetime helpers, explicitly selected raw
allocation policies, runtime-sized arrays, and alignment diagnostics.

## Object lifetime

```cpp
int* value = static_cast<int*>(cu_managed::allocate_bytes(sizeof(int)));
cu_managed::construct_at(value, 42);       // value-initialized construction
cu_managed::destroy_at(value);
cu_managed::deallocate_bytes(value);
```

- `construct_at(p, args...)` performs placement construction. With no
  arguments it value-initializes (`T()`).
- `default_construct_at(p)` performs default-initialization (`T`). For trivial
  types such as `int`, that leaves the storage uninitialized; this is the
  primitive container storage needs.
- `destroy_at(p)` calls the destructor.
- `destroy_range(first, last)` destroys `[first, last)`.
- `relocate_construct(destination, source)` moves when that preserves the
  strong exception guarantee, otherwise copies.

All are `__host__ __device__`.

## Which allocation should I use?

| Need | API |
|---|---|
| Host-only, require the managed heap | `host::allocate` |
| Host-only, managed heap with malloc fallback | `host::allocate_or_malloc` (pointer-only; prefer provenance APIs) |
| Host/device, explicit fallback policy | `allocate_bytes<allocation_fallback>` (pointer-only; prefer provenance APIs) |
| Host/device, track the source for release | `allocate_raw` / `raw_allocation` |
| RAII owner for raw bytes | `managed_raw_allocation` / `make_managed_raw_allocation` |
| Raw bytes, non-throwing host layer | `try_allocate` / `try_deallocate` |
| Raw element storage with a runtime count | `allocate_raw_array` / `deallocate_raw_array` |
| RAII raw element storage | `managed_raw_array<T, fallback>` |
| Shared constructed array | `make_managed_shared<T[]>(count)` |
| Scalar shared ownership | `make_managed_shared<T>` / `make_managed_intrusive<T>` |
| Host-owned scalar lifetime | `make_host_unique<T>` |
| Containers | `stl_allocator<T>` or the array/raw primitives above |

`allocate_bytes` and `allocate_raw` are the host/device bridge; the host-only
functions are for code that never compiles CUDA. Device allocation has no
malloc fallback.

## Raw allocation policies

```cpp
auto pointer = cu_managed::allocate_bytes<
    cu_managed::allocation_fallback::host_malloc>(bytes);
cu_managed::deallocate_bytes<
    cu_managed::allocation_fallback::host_malloc>(pointer);
```

| Policy | Host | Device |
|---|---|---|
| `allocation_fallback::host_malloc` | Managed heap if active, otherwise `malloc`/`aligned_alloc` | Managed heap; no device fallback |
| `allocation_fallback::none` | Managed heap only; throws if unavailable | Managed heap; failure traps |
| `allocation_fallback::host_only` | Always host allocation; works in the CPU-only package | Traps; host-only policy |

`allocate_bytes` throws `std::bad_alloc` on host failure for all policies;
device failure traps. Zero bytes are rounded to one byte.

`allocate_bytes`/`deallocate_bytes` are pointer-only compatibility helpers.
They infer the source from heap state for `host_malloc`, so they should only be
used while the heap lifetime and device binding are stable. New code should
use `allocate_raw`/`deallocate_raw` or `managed_raw_allocation`, which carry
provenance. `deallocate_or_free()` now recognizes managed pointers by checking
whether they lie in the active arena, which makes host-fallback allocations
safe when a heap is initialized later; it still cannot make a pointer valid
after the heap that owns it has been destroyed.

`is_supported_allocation_v<T, Fallback>` reports the compile-time alignment
contract for the selected policy. `none` and `host_malloc` are limited by
`heap_config::dataAlignment`; `host_only` can use larger host alignments through
`aligned_alloc`. `is_heap_aligned_v<T>` is the `none`-policy shorthand.

### Provenance-aware allocation

```cpp
auto allocation =
    cu_managed::allocate_raw<cu_managed::allocation_fallback::host_malloc>(
        bytes, alignof(T));
// allocation.pointer, allocation.source
cu_managed::deallocate_raw(allocation);
```

`managed_raw_allocation` is a move-only RAII owner of a `raw_allocation`. Its
destructor releases through the recorded source; `release()` transfers the
`raw_allocation` to the caller. This is the recommended owner when a raw
allocation may cross heap initialization or destruction.

A host-malloc-backed owner must be destroyed on the host: `deallocate_raw`
traps if a `host_malloc` allocation reaches the device path. Do not move such
an owner across the host/device boundary. `reset(raw_allocation)` releases a
different allocation before adopting the new one; if the pointer is unchanged,
it only updates the recorded source, so pointer/source pairs must describe the
same allocation.

`raw_allocation` records whether the pointer came from the managed heap or from
host allocation. `deallocate_raw` uses that record rather than the current heap
state, so a host-fallback allocation can still be released after the heap is
initialized or destroyed. Managed allocations still require the managed heap to
outlive them.

`allocate_raw` accepts an optional alignment (default 1). The alignment must be
a nonzero power of two. For `none` and `host_malloc`, an active managed heap
must satisfy the requested alignment; an over-aligned request throws on the
host and traps on the device. With no active heap, `host_malloc` uses `malloc`
for alignments up to `alignof(std::max_align_t)` and `aligned_alloc` for larger
alignments; `host_only` always uses that host path. The reported source is
recorded as `host_malloc`, which is the raw-allocation source used by both host
paths.

## Runtime arrays

### Raw uninitialized storage

```cpp
auto storage = cu_managed::make_managed_raw_array<int>(count);
cu_managed::construct_at(storage.data(), 42);
// ...
cu_managed::destroy_range(storage.data(), storage.data() + storage.size());
```

`managed_raw_allocation` owns raw bytes; use `managed_raw_array<T, fallback>`
when the allocation is typed element storage with a runtime count.

`managed_raw_array<T, allocation_fallback>` is a move-only unique owner of
uninitialized storage and delegates its lifetime to `managed_raw_allocation`.
It provides `data()`, `size()`, `empty()`, `release()`, `reset()`, and
`swap()`. The default policy is `allocation_fallback::none`
(strict managed heap); use `managed_raw_array<T, allocation_fallback::host_malloc>`
for managed-or-host fallback, or `managed_raw_array<T,
allocation_fallback::host_only>` for guaranteed host storage (including the
CPU-only package and over-aligned host types). It passes `alignof(T)` to the
raw allocator, so aligned host fallback storage uses `aligned_alloc`.
`release()` returns a provenance-carrying `raw_allocation`, not a bare pointer,
so the released pointer can be destroyed through `deallocate_raw`.

### Shared constructed arrays

```cpp
auto values = cu_managed::make_managed_shared<int[]>(count);
values[0] = 7;
auto copy = values;
cu_managed::managed_weak_ptr<int[]> weak = values;
```

`managed_shared_ptr<T[]>` and `managed_weak_ptr<T[]>` are array
specializations. `make_managed_shared<T[]>(count)` default-constructs the
elements, tracks their lifetime with the shared control block, and supports
host/device reference counting like the scalar form. Bounded arrays such as
`int[3]` are intentionally rejected; use an unbounded array type with a runtime
count.

`managed_raw_array` is the right primitive when a container needs uninitialized
storage until it constructs elements itself.

## Alignment diagnostics

```cpp
static_assert(cu_managed::is_heap_aligned_v<T>);
```

`is_heap_aligned_v<T>` / `is_heap_aligned<T>()` report whether `alignof(T)` fits
the configured heap alignment. Managed allocation helpers reject over-aligned
types with compile-time diagnostics where possible.
