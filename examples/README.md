# Examples

Each example lives in its own subdirectory with a single entry translation unit
(except the multi-TU `newdelete` example):

- [`integration/main.cu`](integration/main.cu) — explicit global `heap_scope`,
  `run_on_pinned_stack`, an `Object`-derived container, and device `new`/`delete`.
- [`local_heap/main.cu`](local_heap/main.cu) — an explicitly owned local heap,
  `*_on` helpers, `make_on`, and `device_heap_scope`.
- [`make/main.cu`](make/main.cu) — `make()` host-side construction.
- [`newdelete/main.cu`](newdelete/main.cu) — multi-TU global device
  `new`/`delete`.
- [`stl_allocator/main.cu`](stl_allocator/main.cu) — standard containers backed
  by the managed heap.
- [`managed_main/main.cu`](managed_main/main.cu) — the `cu_managed_main`
  convenience header and pinned-stack worker.
