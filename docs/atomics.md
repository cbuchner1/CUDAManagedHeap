# System atomic facade

`<cu_managed/atomic.cuh>` provides the single public system-scope atomic facade
used by the mutexes, managed smart-pointer reference counts, and allocator
metadata wrappers.

```cpp
cu_managed::system_atomic_ref<unsigned int> ref(counter);
const unsigned int old = ref.fetch_add(1u);
cu_managed::system_fence();
```

## `system_atomic_ref<T, Local>`

- `system_atomic_ref<T>` (default `Local = true`) uses `std::atomic_ref` on the
  host and `cuda::atomic_ref` with `cuda::thread_scope_system` on the device.
  Memory-order arguments are honored, and device-local storage works.
- `system_atomic_ref<T, false>` is the relaxed direct-intrinsic mode used by the
  allocator metadata wrappers. It requires an unsigned integral type, uses
  direct system-scope intrinsics for read-modify-write operations, and treats
  `load`/`store` as relaxed operations. Memory-order arguments are ignored. It
  is not for device-local storage.
- `T` must be trivially copyable. Read-modify-write operations (`fetch_add`,
  `fetch_sub`, `fetch_and`, `fetch_or`, `fetch_xor`, `fetch_min`, `fetch_max`)
  require an integral type; those operations have explicit static assertions.

Available operations are `load`, `store`, `exchange`,
`compare_exchange_weak`, `compare_exchange_strong`, `fetch_add`, `fetch_sub`,
`fetch_and`, `fetch_or`, `fetch_xor`, `fetch_min`, and `fetch_max`.

### Type and ordering contract

| Path | Device implementation | Types | Ordering |
| --- | --- | --- | --- |
| Host | `std::atomic_ref<T>` | `std::atomic_ref` requirements | honored |
| Device, default | `cuda::atomic_ref<T, cuda::thread_scope_system>` | `cuda::atomic_ref` requirements; broader than the direct-intrinsic mode | honored |
| Device, `Local = false` | direct system intrinsics; relaxed cuda load/store | unsigned integral | ignored (relaxed) |

The default device path supports floating-point and pointer load/store and
compare-exchange where `cuda::atomic_ref` supports them; integral
read-modify-write operations are covered. The direct mode is intentionally
narrow and internal-facing.

`system_fence()` performs a host `std::atomic_thread_fence` or a device
`__threadfence_system`. The device path is a full system fence regardless of the
supplied order argument. Use it with `Local = false` when explicit ordering is
required.

## Scope

System scope is required for host/device contention. The memory must be
reachable by both sides (normally managed memory), and the device must support
concurrent managed access and system-scope atomics. Device-local `Local = true`
objects do not need to be in managed memory.

Device-scope reference counters in `device_shared_ptr`, `device_weak_ptr`, and
`device_ref_counted`, and the allocator's shared-memory warp counter, remain
outside this system-scope facade. They use device/block-scope atomics
intentionally.

See [Synchronization](synchronization.md) for the mutex built on this facade.
