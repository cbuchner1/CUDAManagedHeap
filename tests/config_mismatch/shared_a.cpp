#include <cu_managed/heap_config.hpp>
int shared_a() { return static_cast<int>(cu_managed::heap_config::pagesize); }
