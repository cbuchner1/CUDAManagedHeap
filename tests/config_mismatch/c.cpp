#include <cu_managed/heap_config.hpp>
int c() { return static_cast<int>(cu_managed::heap_config::minChunkSize); }
