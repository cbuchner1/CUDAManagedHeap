# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

project(cu_managed_host VERSION 0.6.6 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CUDAMANAGEDHEAP_VERSIONED_INSTALL
    "Install headers and CMake packages under versioned directories" OFF)
if(CUDAMANAGEDHEAP_VERSIONED_INSTALL)
    set(CMH_INSTALL_VERSION_SUFFIX "-${PROJECT_VERSION}")
    set(CMH_INSTALL_INCLUDEDIR
        "${CMAKE_INSTALL_INCLUDEDIR}/cu_managed${CMH_INSTALL_VERSION_SUFFIX}")
else()
    set(CMH_INSTALL_VERSION_SUFFIX "")
    set(CMH_INSTALL_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
endif()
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
    $<INSTALL_INTERFACE:${CMH_INSTALL_INCLUDEDIR}>)

install(TARGETS cu_managed_host_only
    EXPORT cu_managedHostTargets)
install(DIRECTORY ../include/ DESTINATION ${CMH_INSTALL_INCLUDEDIR})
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
endif()
