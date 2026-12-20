# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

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
        "PAGESIZE;ACCESS_BLOCKS;REGIONSIZE;WASTEFACTOR;MIN_CHUNK_SIZE;DATA_ALIGNMENT;MAX_POOL_PERCENT;USE_COALESCING;RESET_FREED_PAGES;REPLACE_DEVICE_NEW_DELETE;LARGE_ALLOCATIONS"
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
        set(CMH_CONFIGURE_MAX_POOL_PERCENT 50)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_USE_COALESCING)
        set(CMH_CONFIGURE_USE_COALESCING ON)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_RESET_FREED_PAGES)
        set(CMH_CONFIGURE_RESET_FREED_PAGES ON)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_REPLACE_DEVICE_NEW_DELETE)
        set(CMH_CONFIGURE_REPLACE_DEVICE_NEW_DELETE ON)
    endif()
    if(NOT DEFINED CMH_CONFIGURE_LARGE_ALLOCATIONS)
        set(CMH_CONFIGURE_LARGE_ALLOCATIONS ON)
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
    if(CMH_CONFIGURE_REPLACE_DEVICE_NEW_DELETE)
        set(CMH_REPLACE_DEVICE_NEW_DELETE 1)
    else()
        set(CMH_REPLACE_DEVICE_NEW_DELETE 0)
    endif()
    if(CMH_CONFIGURE_LARGE_ALLOCATIONS)
        set(CMH_LARGE_ALLOCATIONS 1)
    else()
        set(CMH_LARGE_ALLOCATIONS 0)
    endif()

    # Normalize numeric spelling before generating the header and identity.
    # This makes 0x10 and 16 produce the same configuration.
    math(EXPR CMH_PAGESIZE "${CMH_CONFIGURE_PAGESIZE}" OUTPUT_FORMAT DECIMAL)
    math(EXPR CMH_ACCESS_BLOCKS "${CMH_CONFIGURE_ACCESS_BLOCKS}" OUTPUT_FORMAT DECIMAL)
    math(EXPR CMH_REGIONSIZE "${CMH_CONFIGURE_REGIONSIZE}" OUTPUT_FORMAT DECIMAL)
    math(EXPR CMH_WASTEFACTOR "${CMH_CONFIGURE_WASTEFACTOR}" OUTPUT_FORMAT DECIMAL)
    math(EXPR CMH_MIN_CHUNK_SIZE "${CMH_CONFIGURE_MIN_CHUNK_SIZE}" OUTPUT_FORMAT DECIMAL)
    math(EXPR CMH_DATA_ALIGNMENT "${CMH_CONFIGURE_DATA_ALIGNMENT}" OUTPUT_FORMAT DECIMAL)
    math(EXPR CMH_MAX_POOL_PERCENT "${CMH_CONFIGURE_MAX_POOL_PERCENT}" OUTPUT_FORMAT DECIMAL)

    # Link-time configuration identity. Every TU that includes the generated
    # header references a configuration-specific anchor symbol. Final
    # executables/shared libraries link an object that defines both that symbol
    # and the common anchor symbol. Two different configurations in one link
    # therefore produce either an undefined reference or a duplicate-symbol
    # error instead of silently mixing heap layouts.
    set(_cmh_config_key
        "${CMH_PAGESIZE};${CMH_ACCESS_BLOCKS};${CMH_REGIONSIZE};"
        "${CMH_WASTEFACTOR};${CMH_MIN_CHUNK_SIZE};${CMH_DATA_ALIGNMENT};"
        "${CMH_MAX_POOL_PERCENT};${CMH_USE_COALESCING};"
        "${CMH_RESET_FREED_PAGES};${CMH_REPLACE_DEVICE_NEW_DELETE};"
        "${CMH_LARGE_ALLOCATIONS}")
    string(SHA256 _cmh_config_hash "${_cmh_config_key}")
    string(SUBSTRING "${_cmh_config_hash}" 0 16 CMH_CONFIG_ID)

    set(_cmh_anchor_target "cu_managed_config_anchor_${CMH_CONFIG_ID}")
    if(NOT TARGET "${_cmh_anchor_target}")
        set(_cmh_anchor_dir
            "${CMAKE_CURRENT_BINARY_DIR}/cu_managed_anchors/${CMH_CONFIG_ID}")
        file(MAKE_DIRECTORY "${_cmh_anchor_dir}")
        file(WRITE "${_cmh_anchor_dir}/anchor.cpp"
            "extern \"C\" const char cu_managed_config_anchor_${CMH_CONFIG_ID} = 0;\n"
            "extern \"C\" const char cu_managed_config_anchor = 0;\n")
        add_library(${_cmh_anchor_target} OBJECT
            "${_cmh_anchor_dir}/anchor.cpp")
        set_target_properties(${_cmh_anchor_target} PROPERTIES
            POSITION_INDEPENDENT_CODE ON)
    endif()

    set(_cmh_config_dir
        "${CMAKE_CURRENT_BINARY_DIR}/${target}_cu_managed_config/include")
    file(MAKE_DIRECTORY "${_cmh_config_dir}/cu_managed")
    configure_file(
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cu_managed_heap_config.hpp.in"
        "${_cmh_config_dir}/cu_managed/heap_config.hpp"
        @ONLY)
    target_include_directories(${target} BEFORE PUBLIC "${_cmh_config_dir}")
    set_target_properties(${target} PROPERTIES
        CU_MANAGED_CONFIG_ID "${CMH_CONFIG_ID}"
        CU_MANAGED_CONFIG_DIR "${_cmh_config_dir}")

    # Only final link products define the common anchor symbol. Static and
    # object libraries carry the configuration-specific reference instead, so
    # they can be linked into a matching executable without duplicating the
    # anchor object.
    get_target_property(_cmh_target_type ${target} TYPE)
    if(_cmh_target_type MATCHES "^(EXECUTABLE|SHARED_LIBRARY|MODULE_LIBRARY)$")
        target_link_libraries(${target} PRIVATE ${_cmh_anchor_target})
    endif()
endfunction()

function(cu_managed_enable_global_heap target)
    cu_managed_check_target(cu_managed_enable_global_heap ${target})

    target_link_libraries(${target} PRIVATE cu_managed::runtime)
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

function(cu_managed_enable_host_api target)
    cu_managed_check_target(cu_managed_enable_host_api ${target})

    get_target_property(_cmh_host_enabled ${target} CU_MANAGED_HOST_API_ENABLED)
    if(_cmh_host_enabled)
        return()
    endif()
    set_target_properties(${target} PROPERTIES CU_MANAGED_HOST_API_ENABLED TRUE)

    get_target_property(_cmh_config_id ${target} CU_MANAGED_CONFIG_ID)
    if(NOT _cmh_config_id)
        message(FATAL_ERROR
            "cu_managed_enable_host_api: call cu_managed_configure(${target}) "
            "before enabling the host API; the implementation is compiled "
            "with that target's generated heap_config")
    endif()
    get_target_property(_cmh_config_dir ${target} CU_MANAGED_CONFIG_DIR)

    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
            "cu_managed_enable_host_api: CUDA language must be enabled to "
            "compile the host API implementation for '${target}'")
    endif()

    if(NOT DEFINED CU_MANAGED_HOST_SOURCE)
        set(_cmh_host_source
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/host_api.cu")
        if(NOT EXISTS "${_cmh_host_source}")
            set(_cmh_host_source
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/host_api.cu")
        endif()
        set(CU_MANAGED_HOST_SOURCE "${_cmh_host_source}")
    endif()

    get_target_property(_cmh_sources ${target} SOURCES)
    set(_cmh_target_has_cuda FALSE)
    foreach(_cmh_source IN LISTS _cmh_sources)
        if(_cmh_source MATCHES "\.(cu|cuh)$")
            set(_cmh_target_has_cuda TRUE)
            break()
        endif()
    endforeach()

    target_link_libraries(${target} PRIVATE
        cu_managed::runtime
        CUDA::cudart)

    if(_cmh_target_has_cuda)
        # Compile the host API in the target's own CUDA compilation, so it
        # inherits the target's generated heap_config.
        target_sources(${target} PRIVATE "${CU_MANAGED_HOST_SOURCE}")
        set_target_properties(${target} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON)
        return()
    endif()

    # CXX-only target: compile a CUDA object library with this target's config
    # and link its objects into the target.
    set(_cmh_host_object "${target}_cu_managed_host_api")
    if(NOT TARGET ${_cmh_host_object})
        add_library(${_cmh_host_object} OBJECT "${CU_MANAGED_HOST_SOURCE}")
        target_include_directories(${_cmh_host_object} BEFORE PRIVATE
            "${_cmh_config_dir}")
        target_link_libraries(${_cmh_host_object} PUBLIC
            cu_managed::runtime
            CUDA::cudart)
        set_target_properties(${_cmh_host_object} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON)
        get_target_property(_cmh_archs ${target} CUDA_ARCHITECTURES)
        if(_cmh_archs)
            set_property(TARGET ${_cmh_host_object} PROPERTY
                CUDA_ARCHITECTURES "${_cmh_archs}")
        endif()
    endif()
    target_link_libraries(${target} PRIVATE ${_cmh_host_object})
    # The final target must run the device link for the CUDA object library.
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)
endfunction()

function(cu_managed_enable_managed_objects target)
    cu_managed_check_target(cu_managed_enable_managed_objects ${target})

    target_link_libraries(${target} PRIVATE cu_managed::library)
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
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Wno-inline-new-delete>)
    elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=2620>)
    endif()
endfunction()
