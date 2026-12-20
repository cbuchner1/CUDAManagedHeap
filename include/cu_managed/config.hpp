// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cstdint>

// Compile-time heap configuration.
//
// One configuration type is shared by every translation unit of a program.
// Projects select it with cu_managed_configure() in CMake, which generates
// <cu_managed/heap_config.hpp>; without that call the installed default header
// aliases heap_config to DefaultHeapConfig.
namespace cu_managed
{
  /**
   * Default compile-time heap configuration.
   *
   * Projects normally select their configuration with cu_managed_configure()
   * in CMake, which generates <cu_managed/heap_config.hpp>. This struct is the
   * fallback used when no generated configuration is present.
   */
  struct DefaultHeapConfig
  {
    static constexpr unsigned pagesize = 16384;
    static constexpr unsigned accessblocks = 8;
    static constexpr unsigned regionsize = 16;
    static constexpr unsigned wastefactor = 2;
    static constexpr bool use_coalescing = true;
    static constexpr bool resetfreedpages = true;
    static constexpr bool replace_device_new_delete = true;
    static constexpr bool large_allocations = false;
    static constexpr unsigned minChunkSize = 0x10;
    static constexpr unsigned dataAlignment = 0x10;

    // Percentage of currently free device memory used as the default upper
    // bound of the global heap's preallocated pool. Only the global heap uses
    // this value; ManagedHeap takes maxmemsize as a constructor argument.
    static constexpr unsigned maxPoolPercent = 90;

    // A stable signature lets initHeap() reject a process that mixed TUs with
    // different configurations.
    static constexpr std::uint64_t signature()
    {
      return (static_cast<std::uint64_t>(pagesize) << 0)
           ^ (static_cast<std::uint64_t>(accessblocks) << 16)
           ^ (static_cast<std::uint64_t>(regionsize) << 24)
           ^ (static_cast<std::uint64_t>(wastefactor) << 32)
           ^ (static_cast<std::uint64_t>(use_coalescing) << 40)
           ^ (static_cast<std::uint64_t>(resetfreedpages) << 41)
           ^ (static_cast<std::uint64_t>(replace_device_new_delete) << 49)
           ^ (static_cast<std::uint64_t>(large_allocations) << 48)
           ^ (static_cast<std::uint64_t>(minChunkSize) << 42)
           ^ (static_cast<std::uint64_t>(dataAlignment) << 50)
           ^ (static_cast<std::uint64_t>(maxPoolPercent) << 58);
    }
  };
}
