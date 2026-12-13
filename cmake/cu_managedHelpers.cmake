# Helpers for consumers of cu_managed.
#
# cu_managed_enable_global_heap(target) enables the global device new/delete
# replacements and the RDC/device link they require.
# cu_managed_enable_managed_objects(target) enables RDC for Object-derived
# classes without installing the global new/delete replacements.
# cu_managed_configure(target ...) generates the single per-target heap
# configuration header.

include_guard(GLOBAL)

function(cu_managed_check_target function_name target)
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "${function_name}: target '${target}' does not exist")
    endif()
    get_target_property(_cmh_type ${target} TYPE)
    if(_cmh_type STREQUAL "INTERFACE_LIBRARY")
        message(FATAL_ERROR
            "${function_name}: '${target}' is an interface library; apply "
            "this to the target that compiles the CUDA sources")
    endif()
endfunction()

function(cu_managed_configure target)
    cu_managed_check_target(cu_managed_configure ${target})

    cmake_parse_arguments(CMH_CONFIGURE ""
        "PAGESIZE;ACCESS_BLOCKS;REGIONSIZE;WASTEFACTOR;MIN_CHUNK_SIZE;DATA_ALIGNMENT;MAX_POOL_PERCENT;USE_COALESCING;RESET_FREED_PAGES"
        "" ${ARGN})

    if(NOT DEFINED CMH_CONFIGURE_PAGESIZE)
        set(CMH_CONFIGURE_PAGESIZE 16384)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_ACCESS_BLOCKS)
        set(CMH_CONFIGURE_ACCESS_BLOCKS 8)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_REGIONSIZE)
        set(CMH_CONFIGURE_REGIONSIZE 16)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_WASTEFACTOR)
        set(CMH_CONFIGURE_WASTEFACTOR 2)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_MIN_CHUNK_SIZE)
        set(CMH_CONFIGURE_MIN_CHUNK_SIZE 0x10)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_DATA_ALIGNMENT)
        set(CMH_CONFIGURE_DATA_ALIGNMENT 0x10)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_MAX_POOL_PERCENT)
        set(CMH_CONFIGURE_MAX_POOL_PERCENT 90)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_USE_COALESCING)
        set(CMH_CONFIGURE_USE_COALESCING ON)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_RESET_FREED_PAGES)
        set(CMH_CONFIGURE_RESET_FREED_PAGES ON)
    endif()

    if(CMH_CONFIGURE_USE_COALESCING)
        set(CMH_USE_COALESCING true)
    else()
        set(CMH_USE_COALESCING false)
    endif()
    if(CMH_CONFIGURE_RESET_FREED_PAGES)
        set(CMH_RESET_FREED_PAGES true)
    else()
        set(CMH_RESET_FREED_PAGES false)
    endif()

    set(CMH_PAGESIZE ${CMH_CONFIGURE_PAGESIZE})
    set(CMH_ACCESS_BLOCKS ${CMH_CONFIGURE_ACCESS_BLOCKS})
    set(CMH_REGIONSIZE ${CMH_CONFIGURE_REGIONSIZE})
    set(CMH_WASTEFACTOR ${CMH_CONFIGURE_WASTEFACTOR})
    set(CMH_MIN_CHUNK_SIZE ${CMH_CONFIGURE_MIN_CHUNK_SIZE})
    set(CMH_DATA_ALIGNMENT ${CMH_CONFIGURE_DATA_ALIGNMENT})
    set(CMH_MAX_POOL_PERCENT ${CMH_CONFIGURE_MAX_POOL_PERCENT})

    set(_cmh_config_dir
        "${CMAKE_CURRENT_BINARY_DIR}/${target}_cu_managed_config/include")
    file(MAKE_DIRECTORY "${_cmh_config_dir}/cu_managed")
    configure_file(
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cu_managed_heap_config.hpp.in"
        "${_cmh_config_dir}/cu_managed/heap_config.hpp"
        @ONLY)
    target_include_directories(${target} BEFORE PRIVATE "${_cmh_config_dir}")
endfunction()

function(cu_managed_enable_global_heap target)
    cu_managed_check_target(cu_managed_enable_global_heap ${target})

    target_link_libraries(${target} PRIVATE cu_managed::heap)
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )

    if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
        find_program(CMH_LLVM_OFFLOAD_BINARY NAMES llvm-offload-binary)
        if(NOT CMH_LLVM_OFFLOAD_BINARY)
            message(FATAL_ERROR
                "cu_managed_enable_global_heap: Clang RDC requires "
                "llvm-offload-binary on PATH (it is part of the llvm-22 package).")
        endif()
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Wno-inline-new-delete>)
    elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=2620>)
    endif()

    # Do not set CUDA_RESOLVE_DEVICE_SYMBOLS here. Device linking is normally
    # deferred to the final executable/shared library so multiple static
    # libraries can resolve their device symbols together.
endfunction()

function(cu_managed_enable_managed_objects target)
    cu_managed_check_target(cu_managed_enable_managed_objects ${target})

    target_link_libraries(${target} PRIVATE cu_managed::allocator)
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )

    if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
        find_program(CMH_LLVM_OFFLOAD_BINARY NAMES llvm-offload-binary)
        if(NOT CMH_LLVM_OFFLOAD_BINARY)
            message(FATAL_ERROR
                "cu_managed_enable_managed_objects: Clang RDC requires "
                "llvm-offload-binary on PATH (it is part of the llvm-22 package).")
        endif()
    elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=2620>)
    endif()
endfunction()

# Deprecated names.
function(cu_managed_heap target)
    message(DEPRECATION
        "cu_managed_heap() is deprecated; use cu_managed_enable_global_heap()")
    cu_managed_enable_global_heap(${target})
endfunction()

function(cu_managed_object target)
    message(DEPRECATION
        "cu_managed_object() is deprecated; use cu_managed_enable_managed_objects()")
    cu_managed_enable_managed_objects(${target})
endfunction()
