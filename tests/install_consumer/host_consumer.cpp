// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/host.hpp>

#include <cstdio>
#include <exception>

int main()
{
  if(!cu_managed::host::available())
  {
    std::puts("host consumer: no CUDA device (skipped)");
    return 0;
  }

  try
  {
    cu_managed::host::initHeap(8U * 1024U * 1024U);
    void* block = cu_managed::host::allocate(64);
    if(block == nullptr)
      return 2;
    cu_managed::host::deallocate(block);

    void* tried = cu_managed::host::try_allocate(64);
    if(tried == nullptr)
      return 3;
    cu_managed::host::try_deallocate(tried);

    cu_managed::host::destroyHeap();
  }
  catch(const std::exception& error)
  {
    std::fprintf(stderr, "host consumer failed: %s\n", error.what());
    return 4;
  }

  std::puts("host consumer: success");
  return 0;
}
