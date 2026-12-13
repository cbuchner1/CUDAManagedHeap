#include "public_lib.hpp"
int public_value() { return static_cast<int>(cu_managed::heap_config::pagesize); }
