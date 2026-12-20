// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/memory>

int cu_managed_memory_link_probe()
{
  auto allocation =
      cu_managed::allocate_raw<cu_managed::allocation_fallback::host_malloc>(
          sizeof(int));
  if(!allocation)
    return 1;
  cu_managed::deallocate_raw(allocation);
  return 0;
}
