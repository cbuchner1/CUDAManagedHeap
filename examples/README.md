# Examples

Each example lives in its own subdirectory with a single entry translation unit
(except the multi-TU `newdelete` example):

- [`integration/main.cu`](integration/main.cu) — explicit global `heap_scope`,
  `run_on_pinned_stack`, an `Object`-derived container, and device `new`/`delete`.
- [`local_heap/main.cu`](local_heap/main.cu) — an explicitly owned local heap,
  `*_on` helpers, `make_host_unique_on`, and `device_heap_scope`.
- [`host_unique/main.cu`](host_unique/main.cu) — `make_host_unique()` host-side construction.
- [`device_unique/main.cu`](device_unique/main.cu) — `make_device_unique()` device-local ownership.
- [`managed_shared/main.cu`](managed_shared/main.cu) — shared and weak managed pointers with host/device reference counting.
- [`device_shared/main.cu`](device_shared/main.cu) — device-only shared/weak ownership using device-scope atomics.
- [`device_intrusive/main.cu`](device_intrusive/main.cu) — device-only intrusive ownership using device-scope atomics.
- [`managed_array/main.cu`](managed_array/main.cu) — runtime-sized managed shared arrays.
- [`system_mutex/main.cu`](system_mutex/main.cu) — host/device system-scope mutex and guard.
- [`managed_intrusive/main.cu`](managed_intrusive/main.cu) — intrusive managed ownership on host and device.
- [`newdelete/main.cu`](newdelete/main.cu) — multi-TU global device
  `new`/`delete`.
- [`stl_allocator/main.cu`](stl_allocator/main.cu) — standard containers backed
  by the managed heap.
- [`managed_main/main.cu`](managed_main/main.cu) — the `cu_managed_main`
  convenience header and pinned-stack worker.
