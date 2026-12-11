# Documentation

- [Heap configuration](heap-configuration.md) — page size, minimum chunk size,
  alignment, pool constraints.
- [Arena internals](arena-internals.md) — growth, lazy metadata, page state.
- [Testing](testing.md) — presets, CTest, resource controls, sanitizer.
- [CMake integration](cmake-integration.md) — installed targets, helpers,
  package use.
- [Managed objects](managed-objects.md) — `Object`, `make_managed`, host/device
  lifetime rules.
- [Pinned-stack threads](pinned-stack.md) — pinned mapped worker stacks and
  `cu_managed_main`.
- [Global device new/delete](device-new-delete.md) — opt-in RDC replacement.
- [Known weaknesses](../WEAKNESSES.md)
- [Differences from the paper](../PAPER_DIFFERENCES.md)
