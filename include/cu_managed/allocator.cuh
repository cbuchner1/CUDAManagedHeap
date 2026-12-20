// SPDX-License-Identifier: MIT
//
// Copyright (C) 2012 Institute for Computer Graphics and Vision,
//                    Graz University of Technology
// Copyright (C) 2014 Institute of Radiation Physics,
//                    Helmholtz-Zentrum Dresden - Rossendorf
// Copyright (C) 2026 Christian Buchner

#pragma once

// Public allocator facade. The ManagedHeap implementation lives in detail.

#include <cu_managed/config.hpp>
#include <cu_managed/detail/allocator.cuh>

namespace cu_managed
{
  /** ManagedHeap alias using an explicit parameter list. */
  template<uint pagesize = DefaultHeapConfig::pagesize,
           uint accessblocks = DefaultHeapConfig::accessblocks,
           uint regionsize = DefaultHeapConfig::regionsize,
           uint wastefactor = DefaultHeapConfig::wastefactor,
           bool use_coalescing = DefaultHeapConfig::use_coalescing,
           bool resetfreedpages = DefaultHeapConfig::resetfreedpages,
           class Config = DefaultHeapConfig>
  using Allocator = detail::ManagedHeap<
      pagesize, accessblocks, regionsize, wastefactor,
      use_coalescing, resetfreedpages, Config>;

  /** ManagedHeap alias using a configuration type. */
  template<class Config>
  using AllocatorFor = detail::ManagedHeap<
      Config::pagesize, Config::accessblocks, Config::regionsize,
      Config::wastefactor, Config::use_coalescing,
      Config::resetfreedpages, Config>;
}
