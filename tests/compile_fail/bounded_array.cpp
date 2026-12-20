// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/memory>

int main()
{
  auto array = cu_managed::make_managed_shared<int[3]>(3);
  (void)array;
  return 0;
}
