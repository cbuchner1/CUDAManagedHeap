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
set(CMAKE_CUDA_ARCHITECTURES 70)

# use RelWithDebInfo build type
set(CMAKE_BUILD_TYPE RelWithDebInfo)

# Both toolchains support C++20. nvcc 12.9 does not support C++23.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

project(cudamanagedheap LANGUAGES CUDA CXX)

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

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/heads/main.zip
    DOWNLOAD_EXTRACT_TIMESTAMP true
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)
find_package(Threads REQUIRED)

enable_testing()

# Build the test suite once per heap configuration. The test source obtains all
# heap template arguments and the minimum chunk size from these definitions.
function(add_managedheap_test target pagesize minchunk accessblocks regionsize wastefactor coalescing resetfreedpages)
    add_executable(${target} tests/test_managedheap.cu)
    target_compile_definitions(${target} PRIVATE
        CMH_TEST_PAGESIZE=${pagesize}
        CMH_MIN_CHUNK_SIZE=${minchunk}
        CMH_TEST_ACCESSBLOCKS=${accessblocks}
        CMH_TEST_REGIONSIZE=${regionsize}
        CMH_TEST_WASTEFACTOR=${wastefactor}
        CMH_TEST_USE_COALESCING=${coalescing}
        CMH_TEST_RESET_FREEDPAGES=${resetfreedpages})
    target_link_libraries(${target} PRIVATE gtest Threads::Threads)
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


add_executable(cudamanagedheap examples/cudamanagedheap.cu)

target_include_directories(cudamanagedheap PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Multi-TU example: device new/delete are redirected to one global managed
# heap. RDC/device linking is mandatory. Kernels are launched through host
# wrappers in their defining TUs because Clang's RDC path currently rejects
# cross-TU <<<>>> kernel launches.
add_executable(cudamanagedheap_newdelete
    examples/cudamanagedheap_newdelete_a.cu
    examples/cudamanagedheap_newdelete_b.cu
    examples/cudamanagedheap_newdelete_main.cu
)
set_target_properties(cudamanagedheap_newdelete PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
target_include_directories(cudamanagedheap_newdelete PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
    target_compile_options(cudamanagedheap_newdelete PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Wno-inline-new-delete>)
elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    target_compile_options(cudamanagedheap_newdelete PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=2620>)
endif()
