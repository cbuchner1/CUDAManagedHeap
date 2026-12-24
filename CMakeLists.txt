# SPDX-License-Identifier: MIT
#
# Copyright (C) 2012 Institute for Computer Graphics and Vision,
#                    Graz University of Technology
# Copyright (C) 2014 Institute of Radiation Physics,
#                    Helmholtz-Zentrum Dresden - Rossendorf
# Copyright (C) 2026 Christian Buchner

cmake_minimum_required(VERSION 3.20)

# Defaults for a plain configure. CMake presets override these per build tree.
if(NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER clang)
endif()
if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER clang++)
endif()
if(NOT CMAKE_CUDA_COMPILER)
  set(CMAKE_CUDA_COMPILER clang++)
endif()

# CUDA specific settings
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures for CUDAManagedHeap")
endif()

# use RelWithDebInfo build type
set(CMAKE_BUILD_TYPE RelWithDebInfo)

# Both toolchains support C++20. nvcc 12.9 does not support C++23.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

project(cudamanagedheap VERSION 0.7.3 LANGUAGES CUDA CXX)

find_package(CUDAToolkit REQUIRED)

# clang is used for C++ and may be used for CUDA; nvcc is supported as the CUDA
# compiler. Configuration-specific settings live in CMakePresets.json.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 20)
  message(FATAL_ERROR
    "clang 20 or newer is required for C++. Found "
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} at ${CMAKE_CXX_COMPILER}.")
endif()
if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 20)
    message(FATAL_ERROR
      "clang 20 or newer is required for CUDA. Found clang "
      "${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}.")
  endif()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-unknown-cuda-version")
elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  # nvcc supports C++20 in the tested CUDA 12.9 toolchain. Its host compiler is
  # selected separately by CMAKE_CUDA_HOST_COMPILER / the preset.
  # Allow the standard-library min/max used in host/device code.
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")
else()
  message(FATAL_ERROR
    "Unsupported CUDA compiler: ${CMAKE_CUDA_COMPILER_ID} "
    "${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}. "
    "Supported compilers are clang++ and nvcc.")
endif()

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
set(CMH_APPLICATION_INCLUDEDIR
    "${CMAKE_INSTALL_INCLUDEDIR}/cu_managed_application${CMH_INSTALL_VERSION_SUFFIX}")
set(CMH_PACKAGE_INSTALL_DIR
    "${CMAKE_INSTALL_LIBDIR}/cmake/cu_managed${CMH_INSTALL_VERSION_SUFFIX}")

# Header-only library target. The stable include prefix is <cu_managed/...>.
# This is the library-facing surface: it does not expose the application
# runtime headers (global new/delete, launch helpers, main, pinned-thread).
add_library(cu_managed_library INTERFACE)
set_target_properties(cu_managed_library PROPERTIES
    EXPORT_NAME library
)
add_library(cu_managed::library ALIAS cu_managed_library)
target_include_directories(cu_managed_library INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMH_INSTALL_INCLUDEDIR}>
)
target_compile_features(cu_managed_library INTERFACE
    cxx_std_20
    cuda_std_20
)
target_compile_options(cu_managed_library INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:Clang>>:-Wno-unknown-cuda-version>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--expt-relaxed-constexpr>
)

# Application-runtime target. It adds the global device new/delete header,
# CUDA launch helpers, main(), and the pinned-thread helper on top of the
# library target. Applications opt into the global new/delete replacement
# explicitly by including <cu_managed/heap.cuh>.
add_library(cu_managed_runtime INTERFACE)
set_target_properties(cu_managed_runtime PROPERTIES
    EXPORT_NAME runtime
)
add_library(cu_managed::runtime ALIAS cu_managed_runtime)
target_link_libraries(cu_managed_runtime INTERFACE cu_managed::library)
target_include_directories(cu_managed_runtime INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/application_include>
    $<INSTALL_INTERFACE:${CMH_APPLICATION_INCLUDEDIR}>
)

include(cmake/cu_managedHelpers.cmake)

install(TARGETS cu_managed_library cu_managed_runtime
    EXPORT cu_managedTargets)
install(DIRECTORY include/ DESTINATION ${CMH_INSTALL_INCLUDEDIR})
install(DIRECTORY application_include/ DESTINATION ${CMH_APPLICATION_INCLUDEDIR})
install(FILES cmake/cu_managedHelpers.cmake
    cmake/cu_managed_heap_config.hpp.in
    DESTINATION ${CMH_PACKAGE_INSTALL_DIR})
install(FILES src/host_api.cu
    DESTINATION ${CMH_PACKAGE_INSTALL_DIR}/src)
install(EXPORT cu_managedTargets
    FILE cu_managedTargets.cmake
    NAMESPACE cu_managed::
    DESTINATION ${CMH_PACKAGE_INSTALL_DIR})

configure_package_config_file(
    cmake/cu_managedConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managedConfig.cmake
    INSTALL_DESTINATION ${CMH_PACKAGE_INSTALL_DIR})
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managedConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managedConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managedConfigVersion.cmake
    DESTINATION ${CMH_PACKAGE_INSTALL_DIR})
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/cu_managed)

# The CPU-only host-fallback package is also configureable as a standalone
# project (cmake -S host -B ...), which does not need CUDA at all.
add_subdirectory(host)

# Also make a build-tree package usable via find_package(cu_managed).
export(EXPORT cu_managedTargets
    FILE ${CMAKE_CURRENT_BINARY_DIR}/cu_managedTargets.cmake
    NAMESPACE cu_managed::)
configure_file(cmake/cu_managedHelpers.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managedHelpers.cmake COPYONLY)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/src)
configure_file(src/host_api.cu
    ${CMAKE_CURRENT_BINARY_DIR}/src/host_api.cu COPYONLY)
configure_file(cmake/cu_managed_heap_config.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/cu_managed_heap_config.hpp.in COPYONLY)

include(CTest)
option(CUDAMANAGEDHEAP_BUILD_TESTS
    "Build CUDAManagedHeap tests" ${BUILD_TESTING})
option(CUDAMANAGEDHEAP_BUILD_EXAMPLES
    "Build CUDAManagedHeap examples" ON)
option(CUDAMANAGEDHEAP_BUILD_STRESS_TESTS
    "Build long-running concurrency stress tests" OFF)
option(CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS
    "Build CPU-oriented host test targets with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(CUDAMANAGEDHEAP_BUILD_TESTS AND
   CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(FetchContent)
  FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.zip
      URL_HASH SHA256=63b9c77751a5b8f492486005f67533fdc58682b67476fcb91650be5958d5195a
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)
  find_package(Threads REQUIRED)

# Build the test suite once per heap configuration. Each target gets its own
# generated <cu_managed/heap_config.hpp>; the test source reads the single
# cu_managed::runtime_config type instead of a pile of macros.
function(add_managedheap_test target pagesize minchunk accessblocks regionsize wastefactor coalescing resetfreedpages)
    add_executable(${target} tests/test_managedheap.cu)
    cu_managed_configure(${target}
        PAGESIZE ${pagesize}
        MIN_CHUNK_SIZE ${minchunk}
        ACCESS_BLOCKS ${accessblocks}
        REGIONSIZE ${regionsize}
        WASTEFACTOR ${wastefactor}
        USE_COALESCING ${coalescing}
        RESET_FREED_PAGES ${resetfreedpages})
    target_link_libraries(${target} PRIVATE gtest Threads::Threads
        cu_managed::library)
    target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    gtest_discover_tests(${target} TEST_PREFIX "${target}." PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
        DISCOVERY_MODE PRE_TEST)
endfunction()

add_managedheap_test(test_managedheap          16384 0x10 8 16 2 true  true)
add_managedheap_test(test_managedheap_4k       4096  0x10 8 16 2 true  true)
add_managedheap_test(test_managedheap_8k       8192  0x10 8 16 2 true  true)
add_managedheap_test(test_managedheap_32k      32768 0x20 8 16 2 true  true)
add_managedheap_test(test_managedheap_64k      65536 0x40 8 16 2 true  true)
add_managedheap_test(test_managedheap_128k     131072 0x80 8 16 2 true true)
add_managedheap_test(test_managedheap_nocoal   16384 0x10 8 16 2 false true)
add_managedheap_test(test_managedheap_noreset  16384 0x10 8 16 2 true  false)
add_managedheap_test(test_managedheap_ab1      16384 0x10 1 4  1 true  true)
add_managedheap_test(test_managedheap_ab1_nocoal 16384 0x10 1 4 1 false true)
add_managedheap_test(test_managedheap_ab1_only   16384 0x10 1 16 2 true true)
add_managedheap_test(test_managedheap_rs4_only   16384 0x10 8 4  2 true true)
add_managedheap_test(test_managedheap_wf1_only   16384 0x10 8 16 1 true true)
add_managedheap_test(test_managedheap_ab1_rs4    16384 0x10 1 4  2 true true)
add_managedheap_test(test_managedheap_ab1_wf1    16384 0x10 1 16 1 true true)
add_managedheap_test(test_managedheap_rs4_wf1    16384 0x10 8 4  1 true true)
add_managedheap_test(test_managedheap_ab16     16384 0x10 16 32 2 true true)
endif()

if(CUDAMANAGEDHEAP_BUILD_EXAMPLES AND
   CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
add_executable(cudamanagedheap_integration examples/integration/main.cu)
# Explicit global heap ownership, pinned stack, Object, and device new/delete.
cu_managed_enable_global_heap(cudamanagedheap_integration)
cu_managed_configure(cudamanagedheap_integration)
cu_managed_enable_host_api(cudamanagedheap_integration)

# Multi-TU example: device new/delete are redirected to one global managed
# heap. RDC/device linking is mandatory. Kernels are launched through host
# wrappers in their defining TUs because Clang's RDC path currently rejects
# cross-TU <<<>>> kernel launches.
add_executable(cudamanagedheap_newdelete
    examples/newdelete/a.cu
    examples/newdelete/b.cu
    examples/newdelete/main.cu
)
cu_managed_enable_global_heap(cudamanagedheap_newdelete)

add_executable(cudamanagedheap_host_unique examples/host_unique/main.cu)
cu_managed_enable_managed_objects(cudamanagedheap_host_unique)
cu_managed_configure(cudamanagedheap_host_unique)
cu_managed_enable_host_api(cudamanagedheap_host_unique)
add_test(NAME cudamanagedheap_host_unique
    COMMAND cudamanagedheap_host_unique)
set_tests_properties(cudamanagedheap_host_unique PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Shared ownership with host/device reference counting and weak pointers.
add_executable(cudamanagedheap_managed_shared examples/managed_shared/main.cu)
cu_managed_configure(cudamanagedheap_managed_shared)
cu_managed_enable_host_api(cudamanagedheap_managed_shared)
add_test(NAME cudamanagedheap_managed_shared
    COMMAND cudamanagedheap_managed_shared)
set_tests_properties(cudamanagedheap_managed_shared PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Device-local unique ownership.
add_executable(cudamanagedheap_device_unique examples/device_unique/main.cu)
cu_managed_configure(cudamanagedheap_device_unique)
cu_managed_enable_host_api(cudamanagedheap_device_unique)
add_test(NAME cudamanagedheap_device_unique
    COMMAND cudamanagedheap_device_unique)
set_tests_properties(cudamanagedheap_device_unique PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Device-only shared ownership with device-scope atomics.
add_executable(cudamanagedheap_device_shared examples/device_shared/main.cu)
cu_managed_configure(cudamanagedheap_device_shared)
cu_managed_enable_host_api(cudamanagedheap_device_shared)
add_test(NAME cudamanagedheap_device_shared
    COMMAND cudamanagedheap_device_shared)
set_tests_properties(cudamanagedheap_device_shared PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Device-only intrusive ownership.
add_executable(cudamanagedheap_device_intrusive examples/device_intrusive/main.cu)
cu_managed_configure(cudamanagedheap_device_intrusive)
cu_managed_enable_host_api(cudamanagedheap_device_intrusive)
add_test(NAME cudamanagedheap_device_intrusive
    COMMAND cudamanagedheap_device_intrusive)
set_tests_properties(cudamanagedheap_device_intrusive PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Intrusive managed ownership.
add_executable(cudamanagedheap_managed_intrusive examples/managed_intrusive/main.cu)
cu_managed_configure(cudamanagedheap_managed_intrusive)
cu_managed_enable_host_api(cudamanagedheap_managed_intrusive)
add_test(NAME cudamanagedheap_managed_intrusive
    COMMAND cudamanagedheap_managed_intrusive)
set_tests_properties(cudamanagedheap_managed_intrusive PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Explicit local heap instance, including device new/delete redirection.
add_executable(cudamanagedheap_local examples/local_heap/main.cu)
cu_managed_enable_global_heap(cudamanagedheap_local)
cu_managed_configure(cudamanagedheap_local)
cu_managed_enable_host_api(cudamanagedheap_local)

# Demonstrates standard containers backed by the managed heap.
add_executable(cudamanagedheap_stl_allocator examples/stl_allocator/main.cu)
cu_managed_configure(cudamanagedheap_stl_allocator)
cu_managed_enable_host_api(cudamanagedheap_stl_allocator)
add_test(NAME cudamanagedheap_stl_allocator
    COMMAND cudamanagedheap_stl_allocator)
set_tests_properties(cudamanagedheap_stl_allocator PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Demonstrates the public system-scope mutex.
add_executable(cudamanagedheap_system_mutex examples/system_mutex/main.cu)
cu_managed_configure(cudamanagedheap_system_mutex)
cu_managed_enable_host_api(cudamanagedheap_system_mutex)
add_test(NAME cudamanagedheap_system_mutex
    COMMAND cudamanagedheap_system_mutex)
set_tests_properties(cudamanagedheap_system_mutex PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Demonstrates runtime-sized shared array ownership.
add_executable(cudamanagedheap_managed_array examples/managed_array/main.cu)
cu_managed_configure(cudamanagedheap_managed_array)
cu_managed_enable_host_api(cudamanagedheap_managed_array)
add_test(NAME cudamanagedheap_managed_array
    COMMAND cudamanagedheap_managed_array)
set_tests_properties(cudamanagedheap_managed_array PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

# Demonstrates the cu_managed_main convenience header (pinned-stack worker).
add_executable(cudamanagedheap_managed_main examples/managed_main/main.cu)
cu_managed_enable_managed_objects(cudamanagedheap_managed_main)
target_link_libraries(cudamanagedheap_managed_main PRIVATE cu_managed::runtime)
endif()

if(CUDAMANAGEDHEAP_BUILD_TESTS AND
   CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
add_test(NAME cu_managed_install_consumer
    COMMAND ${CMAKE_COMMAND}
        -DHEAP_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/install_consumer
        -DINSTALL_PREFIX=${CMAKE_CURRENT_BINARY_DIR}/install_consumer_prefix
        -DCONSUMER_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}/install_consumer_build
        -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}
        -DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/install_consumer/run.cmake)
set_tests_properties(cu_managed_install_consumer PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

add_test(NAME cu_managed_config_link_identity
    COMMAND ${CMAKE_COMMAND}
        -DCU_MANAGED_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
        -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/config_mismatch
        -DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/config_mismatch
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/config_mismatch/run.cmake)

add_test(NAME cudamanagedheap_managed_main
    COMMAND cudamanagedheap_managed_main)
set_tests_properties(cudamanagedheap_managed_main PROPERTIES
    RESOURCE_LOCK gpu RUN_SERIAL TRUE)

add_executable(test_cudamanagedheap_object tests/test_object.cu)
target_link_libraries(test_cudamanagedheap_object PRIVATE gtest_main Threads::Threads)
cu_managed_enable_managed_objects(test_cudamanagedheap_object)
cu_managed_configure(test_cudamanagedheap_object)
cu_managed_enable_host_api(test_cudamanagedheap_object)
gtest_discover_tests(test_cudamanagedheap_object
    TEST_PREFIX "test_cudamanagedheap_object."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

# Verify that heap_config::dataAlignment controls both chunk and page-based
# addresses.
add_executable(test_local_heap tests/test_local_heap.cu)
target_link_libraries(test_local_heap PRIVATE gtest_main Threads::Threads)
cu_managed_enable_global_heap(test_local_heap)
cu_managed_configure(test_local_heap)
cu_managed_enable_host_api(test_local_heap)
gtest_discover_tests(test_local_heap
    TEST_PREFIX "test_local_heap."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_managedheap_large tests/test_large_allocations.cu)
cu_managed_configure(test_managedheap_large
    PAGESIZE 16384
    MIN_CHUNK_SIZE 0x10
    ACCESS_BLOCKS 8
    REGIONSIZE 16
    WASTEFACTOR 2
    LARGE_ALLOCATIONS ON)
target_link_libraries(test_managedheap_large PRIVATE
    gtest_main Threads::Threads cu_managed::library)
cu_managed_enable_global_heap(test_managedheap_large)
gtest_discover_tests(test_managedheap_large
    TEST_PREFIX "test_managedheap_large."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_host_api tests/test_host_api.cpp)
target_link_libraries(test_host_api PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_host_api)
cu_managed_enable_host_api(test_host_api)
gtest_discover_tests(test_host_api
    TEST_PREFIX "test_host_api."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_stl_allocator tests/test_stl_allocator.cu)
target_link_libraries(test_stl_allocator PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_stl_allocator)
cu_managed_enable_host_api(test_stl_allocator)
gtest_discover_tests(test_stl_allocator
    TEST_PREFIX "test_stl_allocator."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_stl_allocator_cpu tests/test_stl_allocator_cpu.cpp)
target_link_libraries(test_stl_allocator_cpu PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_stl_allocator_cpu)
cu_managed_enable_host_api(test_stl_allocator_cpu)
gtest_discover_tests(test_stl_allocator_cpu
    TEST_PREFIX "test_stl_allocator_cpu."
    DISCOVERY_MODE PRE_TEST)

add_executable(test_managed_ptr tests/test_managed_ptr.cu)
target_link_libraries(test_managed_ptr PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_managed_ptr)
cu_managed_enable_host_api(test_managed_ptr)
gtest_discover_tests(test_managed_ptr
    TEST_PREFIX "test_managed_ptr."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_sync tests/test_sync.cu)
target_link_libraries(test_sync PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_sync)
cu_managed_enable_host_api(test_sync)
gtest_discover_tests(test_sync
    TEST_PREFIX "test_sync."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_memory_helpers
    tests/test_memory_helpers.cu
    tests/test_memory_helpers_link.cu)
target_link_libraries(test_memory_helpers PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_memory_helpers)
cu_managed_enable_host_api(test_memory_helpers)
gtest_discover_tests(test_memory_helpers
    TEST_PREFIX "test_memory_helpers."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_array_ptr tests/test_array_ptr.cu)
target_link_libraries(test_array_ptr PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_array_ptr)
cu_managed_enable_host_api(test_array_ptr)
gtest_discover_tests(test_array_ptr
    TEST_PREFIX "test_array_ptr."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_library(compile_fail_bounded_array OBJECT EXCLUDE_FROM_ALL
    tests/compile_fail/bounded_array.cpp)
target_compile_features(compile_fail_bounded_array PRIVATE cxx_std_20)
target_include_directories(compile_fail_bounded_array PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_test(NAME cudamanagedheap_compile_fail_bounded_array
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_CURRENT_BINARY_DIR}
        --target compile_fail_bounded_array)
set_tests_properties(cudamanagedheap_compile_fail_bounded_array PROPERTIES
    WILL_FAIL TRUE)

add_executable(test_raw_array_alignment tests/test_raw_array_alignment.cpp)
target_link_libraries(test_raw_array_alignment PRIVATE gtest_main Threads::Threads)
cu_managed_configure(test_raw_array_alignment DATA_ALIGNMENT 0x40 MIN_CHUNK_SIZE 0x40)
cu_managed_enable_host_api(test_raw_array_alignment)
gtest_discover_tests(test_raw_array_alignment
    TEST_PREFIX "test_raw_array_alignment."
    DISCOVERY_MODE PRE_TEST)

add_executable(test_atomic tests/test_atomic.cu)
target_include_directories(test_atomic PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_atomic PRIVATE gtest_main Threads::Threads)
gtest_discover_tests(test_atomic
    TEST_PREFIX "test_atomic."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_global_heap tests/test_global_heap.cu)
target_link_libraries(test_global_heap PRIVATE gtest_main Threads::Threads)
cu_managed_enable_global_heap(test_global_heap)
gtest_discover_tests(test_global_heap
    TEST_PREFIX "test_global_heap."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

add_executable(test_managedheap_alignment tests/test_alignment.cu)
cu_managed_configure(test_managedheap_alignment
    MIN_CHUNK_SIZE 0x20
    DATA_ALIGNMENT 0x20)
target_link_libraries(test_managedheap_alignment PRIVATE
    gtest_main Threads::Threads cu_managed::library)
gtest_discover_tests(test_managedheap_alignment
    TEST_PREFIX "test_managedheap_alignment."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

# Device array-new writes an element-count cookie in front of the returned
# pointer; the heap array operators must reserve room for it.
add_executable(test_cudamanagedheap_newdelete_arrays tests/test_newdelete_arrays.cu)
target_link_libraries(test_cudamanagedheap_newdelete_arrays PRIVATE
    gtest_main Threads::Threads cu_managed::library)
cu_managed_enable_global_heap(test_cudamanagedheap_newdelete_arrays)
gtest_discover_tests(test_cudamanagedheap_newdelete_arrays
    TEST_PREFIX "test_cudamanagedheap_newdelete_arrays."
    PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE
    DISCOVERY_MODE PRE_TEST)

if(CUDAMANAGEDHEAP_BUILD_STRESS_TESTS)
  add_executable(test_managedheap_stress tests/test_managedheap.cu)
  cu_managed_configure(test_managedheap_stress)
  target_compile_definitions(test_managedheap_stress PRIVATE
      CMH_TEST_ITERATIONS=1000)
  target_link_libraries(test_managedheap_stress PRIVATE
      gtest Threads::Threads cu_managed::library)
  target_include_directories(test_managedheap_stress PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR})
  gtest_discover_tests(test_managedheap_stress
      TEST_PREFIX "test_managedheap_stress."
      TEST_FILTER "ManagedHeapTest.StressRandomAllocFree:ManagedHeapTest.HostMultiThreadStress:ManagedHeapTest.RandomChurnOnDevice:ManagedHeapTest.ConcurrentLargeAllocations:ManagedHeapTest.ConcurrentHostDeviceAllocFree:ManagedHeapTest.ConcurrentDeviceStreams"
      PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE LABELS stress
      DISCOVERY_MODE PRE_TEST)
endif()

# Run the test executables under compute-sanitizer when that tool is available
# alongside the configured CUDA compiler. This is an opt-in developer target,
# not part of the default CTest run.
get_filename_component(_cmh_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(CMH_COMPUTE_SANITIZER
    NAMES compute-sanitizer
    HINTS "${_cmh_cuda_bin}" "${CUDAToolkit_BIN_DIR}")
if(CMH_COMPUTE_SANITIZER)
  set(CU_MANAGED_TEST_TARGETS
      test_managedheap
      test_managedheap_4k
      test_managedheap_8k
      test_managedheap_32k
      test_managedheap_64k
      test_managedheap_128k
      test_managedheap_nocoal
      test_managedheap_noreset
      test_managedheap_ab1
      test_managedheap_ab1_nocoal
      test_managedheap_ab1_only
      test_managedheap_rs4_only
      test_managedheap_wf1_only
      test_managedheap_ab1_rs4
      test_managedheap_ab1_wf1
      test_managedheap_rs4_wf1
      test_managedheap_ab16
      test_cudamanagedheap_object
      test_local_heap
      test_managedheap_large
      test_host_api
      test_stl_allocator
      test_stl_allocator_cpu
      test_managed_ptr
      test_sync
      test_memory_helpers
      test_array_ptr
      test_raw_array_alignment
      test_atomic
      test_global_heap
      test_managedheap_alignment
      test_cudamanagedheap_newdelete_arrays)
  if(CUDAMANAGEDHEAP_BUILD_STRESS_TESTS)
    list(APPEND CU_MANAGED_TEST_TARGETS test_managedheap_stress)
  endif()
  set(_cmh_sanitizer_commands)
  foreach(_cmh_test IN LISTS CU_MANAGED_TEST_TARGETS)
    list(APPEND _cmh_sanitizer_commands
        COMMAND "${CMH_COMPUTE_SANITIZER}" --tool memcheck
                --error-exitcode=99
                "$<TARGET_FILE:${_cmh_test}>" --gtest_color=no)
  endforeach()
  add_custom_target(cu_managed_check_sanitizers
      ${_cmh_sanitizer_commands}
      DEPENDS ${CU_MANAGED_TEST_TARGETS}
      USES_TERMINAL VERBATIM)
  set(_cmh_racecheck_commands)
  foreach(_cmh_test IN LISTS CU_MANAGED_TEST_TARGETS)
    list(APPEND _cmh_racecheck_commands
        COMMAND "${CMH_COMPUTE_SANITIZER}" --tool racecheck
                --racecheck-report hazard --error-exitcode=99
                "$<TARGET_FILE:${_cmh_test}>" --gtest_color=no)
  endforeach()
  add_custom_target(cu_managed_check_racecheck
      ${_cmh_racecheck_commands}
      DEPENDS ${CU_MANAGED_TEST_TARGETS}
      USES_TERMINAL VERBATIM)
else()
  message(STATUS
      "compute-sanitizer not found; cu_managed sanitizer targets are unavailable")
endif()

# Opt-in Valgrind memcheck targets for CPU-only test executables.
find_program(CMH_VALGRIND_EXECUTABLE NAMES valgrind)
set(_cmh_cpu_memcheck_targets)
foreach(_cmh_test test_host_api test_stl_allocator_cpu test_raw_array_alignment
                   cu_managed_host_smoke)
  if(TARGET ${_cmh_test})
    list(APPEND _cmh_cpu_memcheck_targets ${_cmh_test})
  endif()
endforeach()
if(CMH_VALGRIND_EXECUTABLE AND _cmh_cpu_memcheck_targets)
  set(_cmh_cpu_memcheck_commands)
  foreach(_cmh_test IN LISTS _cmh_cpu_memcheck_targets)
    list(APPEND _cmh_cpu_memcheck_commands
        COMMAND "${CMH_VALGRIND_EXECUTABLE}" --tool=memcheck
                --leak-check=full --errors-for-leak-kinds=definite
                --error-exitcode=99 "$<TARGET_FILE:${_cmh_test}>"
                --gtest_color=no)
  endforeach()
  add_custom_target(cu_managed_check_cpu_memcheck
      ${_cmh_cpu_memcheck_commands}
      DEPENDS ${_cmh_cpu_memcheck_targets}
      USES_TERMINAL VERBATIM)
else()
  message(STATUS
      "Valgrind or CPU-only test targets not found; cu_managed_check_cpu_memcheck target is unavailable")
endif()

if(CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR
        "CUDAMANAGEDHEAP_ENABLE_CPU_SANITIZERS requires GCC or Clang.")
  endif()
  set(_cmh_cpu_sanitize_targets)
  foreach(_cmh_test test_host_api test_stl_allocator_cpu test_raw_array_alignment
                     cu_managed_host_smoke)
    if(TARGET ${_cmh_test})
      list(APPEND _cmh_cpu_sanitize_targets ${_cmh_test})
    endif()
  endforeach()
  foreach(_cmh_test IN LISTS _cmh_cpu_sanitize_targets)
    target_compile_options(${_cmh_test} PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
        -fno-sanitize-recover=undefined)
    target_link_options(${_cmh_test} PRIVATE -fsanitize=address,undefined)
  endforeach()
  if(_cmh_cpu_sanitize_targets)
    message(STATUS
        "CUDAManagedHeap: CPU sanitizers enabled for ${_cmh_cpu_sanitize_targets}")
  endif()
endif()
endif()
