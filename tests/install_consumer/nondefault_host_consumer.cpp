// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <cstdio>
#include <exception>

static_assert(cu_managed::heap_config::pagesize == 4096,
              "non-default host consumer did not receive its generated config");

int main()
{
  if(!cu_managed::host::available())
  {
    std::puts("non-default host consumer: no CUDA device (skipped)");
    return 0;
  }

  try
  {
    cu_managed::host::initHeap(8U * 1024U * 1024U);
    void* block = cu_managed::host::allocate(64);
    if(block == nullptr)
      return 2;
    cu_managed::host::deallocate(block);
    cu_managed::host::destroyHeap();
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "non-default host consumer failed: %s\n",
                 error.what());
    return 3;
  }

  std::puts("non-default host consumer: success");
  return 0;
}
