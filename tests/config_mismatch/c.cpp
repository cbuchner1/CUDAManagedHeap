// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/heap_config.hpp>
int c() { return static_cast<int>(cu_managed::heap_config::minChunkSize); }
