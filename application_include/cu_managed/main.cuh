// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include "pinned_thread.cuh"

#include <cstdio>
#include <exception>

// Define CU_MANAGED_MAIN in exactly one translation unit before including this
// header. The header supplies main() and runs cu_managed_main() on a
// pinned-stack worker. Heap ownership is intentionally not part of this helper;
// compose it explicitly:
//
//   int main(int argc, char** argv)
//   {
//     cu_managed::heap_scope heap(...);
//     return cu_managed::run_on_pinned_stack(cu_managed_main, argc, argv);
//   }
#ifdef CU_MANAGED_MAIN
extern int cu_managed_main(int argc, char** argv);

int main(int argc, char** argv)
{
  try
  {
    return cu_managed::run_on_pinned_stack(cu_managed_main, argc, argv);
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "cu_managed_main failed: %s\n", error.what());
    return 1;
  }
}
#endif
