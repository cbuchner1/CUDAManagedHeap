# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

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

add_library(public_lib STATIC public_lib.cpp)
target_include_directories(public_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(public_lib PUBLIC cu_managed::allocator)
cu_managed_configure(public_lib
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)

add_executable(public_match public_match.cpp)
cu_managed_configure(public_match
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)
target_link_libraries(public_match PRIVATE public_lib)

add_executable(public_mismatch public_mismatch.cpp)
cu_managed_configure(public_mismatch
    PAGESIZE 4096
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)
target_link_libraries(public_mismatch PRIVATE public_lib)

add_library(shared_a SHARED shared_a.cpp)
target_link_libraries(shared_a PUBLIC cu_managed::allocator)
cu_managed_configure(shared_a
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)
set_target_properties(shared_a PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(shared_match shared_main.cpp)
cu_managed_configure(shared_match
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16)
target_link_libraries(shared_match PRIVATE shared_a)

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
