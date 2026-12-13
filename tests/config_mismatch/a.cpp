#include <cu_managed/heap_config.hpp>
int a() { return static_cast<int>(cu_managed::heap_config::pagesize); }
