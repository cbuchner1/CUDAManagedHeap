#pragma once

// Default project heap configuration. A build that calls
// cu_managed_configure(target ...) puts a generated header with the same
// include path earlier on the target's include path, shadowing this file.
#include "config.hpp"

namespace cu_managed
{
  using heap_config = DefaultHeapConfig;
}
