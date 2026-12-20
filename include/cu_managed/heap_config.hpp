// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

// Default project heap configuration. A build that calls
// cu_managed_configure(target ...) puts a generated header with the same
// include path earlier on the target's include path, shadowing this file.
#include "config.hpp"

#define CU_MANAGED_REPLACE_DEVICE_NEW_DELETE 1
#define CU_MANAGED_LARGE_ALLOCATIONS 0

namespace cu_managed
{
  using heap_config = DefaultHeapConfig;
}
