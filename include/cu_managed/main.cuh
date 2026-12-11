#pragma once

#include "pinned_thread.cuh"

#include <cstdio>
#include <exception>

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
