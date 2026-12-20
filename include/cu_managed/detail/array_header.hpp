// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#pragma once

#include <cstddef>
#include <cstdint>

namespace cu_managed
{
  // Element count header shared by the global and host array helpers. It is
  // large enough to hold the 32-bit count and to keep the payload aligned for T.
  template<class T>
  constexpr std::size_t array_header_bytes()
  {
    constexpr std::size_t minimum = sizeof(std::uint32_t) > alignof(T)
        ? sizeof(std::uint32_t)
        : alignof(T);
    return (minimum + alignof(T) - 1) / alignof(T) * alignof(T);
  }
}
