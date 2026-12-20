// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Internal host-fallback release helper used by Object's host operators. It is
// not part of the public allocation API; new code must use the provenance-aware
// allocate_raw()/deallocate_raw() pair.

#include <cstddef>
#include <cstdlib>

namespace cu_managed
{
  namespace detail
  {
#if defined(CU_MANAGED_HOST_ONLY)
    inline void deallocate_host_or_managed(void* pointer) noexcept
    {
      std::free(pointer);
    }
#else
    void deallocate_host_or_managed(void* pointer) noexcept;
#endif
  }
}
