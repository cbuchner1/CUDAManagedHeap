# Host/device synchronization

`<cu_managed/sync.cuh>` provides a test-and-set lock whose state can live in
managed memory and be contended by host and device threads.

```cpp
struct Counter
{
  cu_managed::system_mutex mutex;
  int value = 0;
};

__global__ void increment(Counter* counter)
{
  cu_managed::system_lock_guard guard(counter->mutex);
  ++counter->value;
}
```

## Types

- `cu_managed::system_mutex` — non-copyable, non-recursive mutex.
  - `lock()`, `try_lock()`, `unlock()`.
- `cu_managed::system_lock_guard` — scoped lock; unlocks in its destructor.
- `cu_managed::dual_system_lock` — locks two mutexes in address order so
  opposite lock orders cannot deadlock. If both arguments are the same mutex,
  it is locked once.

Host waiters yield the CPU thread; device waiters use `__nanosleep` on sm_70+.
The lock is not fair and should be used for correctness, not as a
high-throughput scheduling primitive.

## Requirements

- The mutex must be in memory visible to every contending host and device
  thread, normally managed memory.
- Host/device contention requires concurrent managed access and system-scope
  atomics.
- The host-only path uses `std::atomic_ref`; it does not require a CUDA device.
- The mutex does not make arbitrary payload data thread-safe; it only protects
  code that consistently acquires the lock.
- A mutex in device-local memory works for objects that live on a device stack,
  but such an object is private to one device thread, so the lock provides no
  cross-thread exclusion. Use managed memory for a lock shared across threads.

Do **not** hold a `system_mutex` across a blocking CUDA API, especially
`cudaDeviceSynchronize`, or across any host operation that can block
indefinitely. A host thread can be preempted while holding the lock and stall
the GPU; a device thread holding the lock while the host performs a device-wide
synchronization can deadlock. Keep critical sections short and non-blocking.

A readers/writer lock is intentionally not provided yet; its fairness and
host-preemption behavior need a separate design.

See [examples/system_mutex/main.cu](../examples/system_mutex/main.cu).
