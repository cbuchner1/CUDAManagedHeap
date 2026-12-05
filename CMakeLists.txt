cmake_minimum_required(VERSION 3.20)

# Use clang for all languages. clang 20 or newer is required; tested with 20 and 22.
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_CUDA_COMPILER clang++)

# CUDA specific settings
set(CMAKE_CUDA_ARCHITECTURES 70)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-unknown-cuda-version")

# use RelWithDebInfo build type
set(CMAKE_BUILD_TYPE RelWithDebInfo)

# set language standards to C++23
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CUDA_STANDARD 23)

project(cudamanagedheap LANGUAGES CUDA CXX)

# The C++ and CUDA compilers must both be clang 20 or newer.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 20)
  message(FATAL_ERROR
    "clang 20 or newer is required for C++. Found "
    "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} at ${CMAKE_CXX_COMPILER}.")
endif()
if(NOT CMAKE_CUDA_COMPILER_ID STREQUAL "Clang" OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 20)
  message(FATAL_ERROR
    "clang 20 or newer is required for CUDA. Found "
    "${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION} at ${CMAKE_CUDA_COMPILER}.")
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
    gtest_discover_tests(${target} TEST_PREFIX "${target}." PROPERTIES RESOURCE_LOCK gpu RUN_SERIAL TRUE)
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
