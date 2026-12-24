# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

project(cu_managed_host VERSION 0.7.3 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CUDAMANAGEDHEAP_VERSIONED_INSTALL
    "Install headers and CMake packages under versioned directories" OFF)
option(CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS
    "Build host-only C++ targets with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(CUDAMANAGEDHEAP_VERSIONED_INSTALL)
    set(CMH_INSTALL_VERSION_SUFFIX "-${PROJECT_VERSION}")
else()
    set(CMH_INSTALL_VERSION_SUFFIX "")
endif()
set(CMH_HOST_INCLUDEDIR
    "${CMAKE_INSTALL_INCLUDEDIR}/cu_managed_host${CMH_INSTALL_VERSION_SUFFIX}")
set(CMH_HOST_PACKAGE_INSTALL_DIR
    "${CMAKE_INSTALL_LIBDIR}/cmake/cu_managed_host${CMH_INSTALL_VERSION_SUFFIX}")

# Header-only host fallback. This target intentionally has no CUDA language,
# no CUDAToolkit dependency, and no device new/delete replacement.
add_library(cu_managed_host_only INTERFACE)
set_target_properties(cu_managed_host_only PROPERTIES
    EXPORT_NAME host_only)
add_library(cu_managed_host::host_only ALIAS cu_managed_host_only)

target_compile_features(cu_managed_host_only INTERFACE cxx_std_20)
target_compile_definitions(cu_managed_host_only INTERFACE
    CU_MANAGED_HOST_ONLY=1)
target_include_directories(cu_managed_host_only INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:${CMH_HOST_INCLUDEDIR}>)

install(TARGETS cu_managed_host_only
    EXPORT cu_managedHostTargets)
# Curated host-only header set. CUDA-facing and application-runtime headers are
# intentionally not installed by this package; use the CUDA package for those.
set(CMH_HOST_HEADERS
    alignment.hpp
    allocation_policy.hpp
    atomic.cuh
    config.hpp
    heap_config.hpp
    host.hpp
    memory
    object.cuh
    stl_allocator.hpp
    sync.cuh)
set(CMH_HOST_DETAIL_HEADERS
    detail/allocation.cuh
    detail/array_header.hpp
    detail/array_ptr.cuh
    detail/host_fallback.hpp
    detail/lifetime.cuh
    detail/managed_ptr.cuh
    detail/raw_array.cuh)
set(CMH_HOST_HEADER_PATHS)
foreach(_cmh_header IN LISTS CMH_HOST_HEADERS)
    list(APPEND CMH_HOST_HEADER_PATHS "../include/cu_managed/${_cmh_header}")
endforeach()
set(CMH_HOST_DETAIL_HEADER_PATHS)
foreach(_cmh_header IN LISTS CMH_HOST_DETAIL_HEADERS)
    list(APPEND CMH_HOST_DETAIL_HEADER_PATHS "../include/cu_managed/${_cmh_header}")
endforeach()
install(FILES ${CMH_HOST_HEADER_PATHS}
    DESTINATION ${CMH_HOST_INCLUDEDIR}/cu_managed)
install(FILES ${CMH_HOST_DETAIL_HEADER_PATHS}
    DESTINATION ${CMH_HOST_INCLUDEDIR}/cu_managed/detail)
install(FILES ../LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/cu_managed_host)

configure_package_config_file(
    ../cmake/cu_managedHostConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managed_hostConfig.cmake
    INSTALL_DESTINATION ${CMH_HOST_PACKAGE_INSTALL_DIR})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managed_hostConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managed_hostConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managed_hostConfigVersion.cmake
    DESTINATION ${CMH_HOST_PACKAGE_INSTALL_DIR})
install(EXPORT cu_managedHostTargets
    FILE cu_managed_hostTargets.cmake
    NAMESPACE cu_managed_host::
    DESTINATION ${CMH_HOST_PACKAGE_INSTALL_DIR})

include(CTest)
option(CUDAMANAGEDHEAP_HOST_ONLY_BUILD_TESTS
    "Build the standalone host-only smoke test" ON)
if(CUDAMANAGEDHEAP_HOST_ONLY_BUILD_TESTS AND
   CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    add_executable(cu_managed_host_smoke tests/host_smoke.cpp)
    target_link_libraries(cu_managed_host_smoke PRIVATE cu_managed_host_only)
    add_test(NAME cu_managed_host_smoke COMMAND cu_managed_host_smoke)
    if(CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS)
      if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR
            "CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS requires GCC or Clang.")
      endif()
      target_compile_options(cu_managed_host_smoke PRIVATE
          -fsanitize=address,undefined -fno-omit-frame-pointer
          -fno-sanitize-recover=undefined)
      target_link_options(cu_managed_host_smoke PRIVATE
          -fsanitize=address,undefined)
      message(STATUS
          "CUDAManagedHeap host: CPU sanitizers enabled for cu_managed_host_smoke")
    endif()
    find_program(CMH_VALGRIND_EXECUTABLE NAMES valgrind)
    if(CMH_VALGRIND_EXECUTABLE)
      add_custom_target(cu_managed_check_cpu_memcheck
          COMMAND "${CMH_VALGRIND_EXECUTABLE}" --tool=memcheck
                  --leak-check=full --errors-for-leak-kinds=definite
                  --error-exitcode=99 "$<TARGET_FILE:cu_managed_host_smoke>"
          DEPENDS cu_managed_host_smoke
          USES_TERMINAL VERBATIM)
    else()
      message(STATUS
          "Valgrind not found; cu_managed_check_cpu_memcheck target is unavailable")
    endif()
endif()
