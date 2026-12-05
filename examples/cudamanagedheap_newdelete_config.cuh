#pragma once

// Project-wide heap configuration for the global device new/delete example.
// Every translation unit must include this header, or an equivalent header
// with exactly the same definitions, before using cu_managed/heap.cuh.
#ifndef CMH_MIN_CHUNK_SIZE
#define CMH_MIN_CHUNK_SIZE 0x10
#endif

#ifndef CMH_NEWDELETE_HEAPARGS
#define CMH_NEWDELETE_HEAPARGS 16384, 8, 16, 2, true, true
#endif

#include <cu_managed/heap.cuh>
