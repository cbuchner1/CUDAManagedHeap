# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.25)
project(cu_managed_install_consumer LANGUAGES CXX CUDA)

find_package(cu_managed 0.7.1 EXACT CONFIG REQUIRED)

# CXX-only consumer: cu_managed_enable_host_api() must use the per-target
# CUDA object-library path.
add_executable(host_consumer host_consumer.cpp)
cu_managed_configure(host_consumer)
cu_managed_enable_host_api(host_consumer)

# CUDA consumer: cu_managed_enable_host_api() must add the host implementation
# directly to the target and compile it with the same generated configuration.
add_executable(cuda_consumer cuda_consumer.cu)
cu_managed_configure(cuda_consumer)
cu_managed_enable_host_api(cuda_consumer)

function(configure_4k target)
  cu_managed_configure(${target}
      PAGESIZE 4096
      ACCESS_BLOCKS 8
      REGIONSIZE 16
      WASTEFACTOR 2
      MIN_CHUNK_SIZE 16
      DATA_ALIGNMENT 16)
endfunction()

add_executable(nondefault_host_consumer nondefault_host_consumer.cpp)
configure_4k(nondefault_host_consumer)
cu_managed_enable_host_api(nondefault_host_consumer)

add_executable(nondefault_cuda_consumer nondefault_cuda_consumer.cu)
configure_4k(nondefault_cuda_consumer)
cu_managed_enable_host_api(nondefault_cuda_consumer)

add_executable(large_consumer large_consumer.cu)
cu_managed_configure(large_consumer
    PAGESIZE 16384
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    MIN_CHUNK_SIZE 16
    DATA_ALIGNMENT 16
    LARGE_ALLOCATIONS ON)
cu_managed_enable_host_api(large_consumer)
