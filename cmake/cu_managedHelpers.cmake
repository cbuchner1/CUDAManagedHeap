# Helpers for consumers of cu_managed.
#
# The device new/delete header requires relocatable device code and a device
# link step. Apply this function to every target that compiles CUDA sources
# including <cu_managed/heap.cuh>. A final executable or
# shared library must also be part of the device link.

include_guard(GLOBAL)

function(cu_managed_heap target)
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "cu_managed_heap: target '${target}' does not exist")
    endif()

    get_target_property(_cmh_type ${target} TYPE)
    if(_cmh_type STREQUAL "INTERFACE_LIBRARY")
        message(FATAL_ERROR
            "cu_managed_heap: '${target}' is an interface "
            "library; apply this to the target that compiles the CUDA sources")
    endif()

    target_link_libraries(${target} PRIVATE cu_managed::heap)
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )

    if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
        find_program(CMH_LLVM_OFFLOAD_BINARY NAMES llvm-offload-binary)
        if(NOT CMH_LLVM_OFFLOAD_BINARY)
            message(FATAL_ERROR
                "cu_managed_heap: Clang RDC requires "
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

function(cu_managed_object target)
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "cu_managed_object: target '${target}' does not exist")
    endif()

    get_target_property(_cmh_type ${target} TYPE)
    if(_cmh_type STREQUAL "INTERFACE_LIBRARY")
        message(FATAL_ERROR
            "cu_managed_object: '${target}' is an interface library; apply "
            "this to the target that compiles the CUDA sources")
    endif()

    target_link_libraries(${target} PRIVATE cu_managed::allocator)
    set_target_properties(${target} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )

    if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
        find_program(CMH_LLVM_OFFLOAD_BINARY NAMES llvm-offload-binary)
        if(NOT CMH_LLVM_OFFLOAD_BINARY)
            message(FATAL_ERROR
                "cu_managed_object: Clang RDC requires "
                "llvm-offload-binary on PATH (it is part of the llvm-22 package).")
        endif()
    elseif(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=2620>)
    endif()
endfunction()
