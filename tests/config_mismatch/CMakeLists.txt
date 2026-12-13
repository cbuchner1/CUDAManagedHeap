cmake_minimum_required(VERSION 3.25)
project(cu_managed_config_mismatch LANGUAGES CXX)

find_package(cu_managed CONFIG REQUIRED)

function(add_config_library name page)
  add_library(${name} STATIC ${name}.cpp)
  target_link_libraries(${name} PRIVATE cu_managed::allocator)
  cu_managed_configure(${name}
      PAGESIZE ${page}
      ACCESS_BLOCKS 8
      REGIONSIZE 16
      WASTEFACTOR 2
      MIN_CHUNK_SIZE 16
      DATA_ALIGNMENT 0x10)
endfunction()

add_config_library(a 16384)
# Same semantics as a, but with a hexadecimal spelling for one field.
add_library(c STATIC c.cpp)
target_link_libraries(c PRIVATE cu_managed::allocator)
cu_managed_configure(c
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 0x10
    DATA_ALIGNMENT 16)
add_config_library(b 4096)

add_executable(canonical_match main_ac.cpp)
cu_managed_configure(canonical_match
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)
target_link_libraries(canonical_match PRIVATE a c)

add_executable(link_mismatch main_ab.cpp)
cu_managed_configure(link_mismatch
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)
target_link_libraries(link_mismatch PRIVATE a b)
