// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

#include <cu_managed/memory>
#include <cu_managed/object.cuh>
#include <cu_managed/stl_allocator.hpp>
#include <cu_managed/sync.cuh>

#include <cassert>
#include <cstdint>
#include <vector>

struct alignas(64) AlignedObject : cu_managed::Object
{
  int value = 7;
};

struct StrictObject : cu_managed::ManagedObject
{
  int value = 3;
};

int main()
{
  assert(!cu_managed::host::available());
  assert(!cu_managed::host::heapInitialized());

  auto storage = cu_managed::make_managed_raw_array<
      int, cu_managed::allocation_fallback::host_only>(4);
  assert(storage);
  cu_managed::construct_at(storage.data(), 42);
  assert(*storage.data() == 42);
  cu_managed::destroy_at(storage.data());

  auto raw = cu_managed::allocate_raw<
      cu_managed::allocation_fallback::host_only>(
      sizeof(AlignedObject), alignof(AlignedObject));
  assert(raw);
  assert(raw.source == cu_managed::allocation_source::host_malloc);
  cu_managed::deallocate_raw(raw);

  AlignedObject* object = new AlignedObject();
  assert(object->value == 7);
  assert(reinterpret_cast<std::uintptr_t>(object) %
             alignof(AlignedObject) == 0u);
  delete object;

  AlignedObject* array = new AlignedObject[3];
  assert(array[2].value == 7);
  delete[] array;

  bool strict_failed = false;
  try
  {
    StrictObject* strict = new StrictObject();
    delete strict;
  }
  catch(const std::bad_alloc&)
  {
    strict_failed = true;
  }
  assert(strict_failed);

  std::vector<int, cu_managed::stl_allocator<int>> values(4, 3);
  assert(values[3] == 3);

  std::vector<int, cu_managed::stl_allocator<
      int, cu_managed::allocation_fallback::host_only>> host_values(4, 5);
  assert(host_values[3] == 5);

  cu_managed::system_mutex mutex;
  mutex.lock();
  mutex.unlock();

  return 0;
}
