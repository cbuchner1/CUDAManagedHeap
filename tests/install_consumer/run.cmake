# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

foreach(required HEAP_BUILD_DIR SOURCE_DIR INSTALL_PREFIX CONSUMER_BUILD_DIR)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "${required} is required")
  endif()
endforeach()

file(REMOVE_RECURSE "${INSTALL_PREFIX}" "${CONSUMER_BUILD_DIR}")

execute_process(
  COMMAND "${CMAKE_COMMAND}" --install "${HEAP_BUILD_DIR}"
          --prefix "${INSTALL_PREFIX}"
  RESULT_VARIABLE install_result
  OUTPUT_VARIABLE install_output
  ERROR_VARIABLE install_error)
if(NOT install_result EQUAL 0)
  message(FATAL_ERROR
      "install failed:\n${install_output}\n${install_error}")
endif()

set(configure_command
    "${CMAKE_COMMAND}"
    -S "${SOURCE_DIR}"
    -B "${CONSUMER_BUILD_DIR}"
    -DCMAKE_PREFIX_PATH=${INSTALL_PREFIX}
    -DCMAKE_BUILD_TYPE=Release)
if(DEFINED CMAKE_CUDA_COMPILER AND NOT CMAKE_CUDA_COMPILER STREQUAL "")
  list(APPEND configure_command
       -DCMAKE_CUDA_COMPILER=${CMAKE_CUDA_COMPILER})
endif()
if(DEFINED CMAKE_CUDA_ARCHITECTURES AND
   NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  list(APPEND configure_command
       -DCMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES})
endif()

execute_process(
  COMMAND ${configure_command}
  RESULT_VARIABLE configure_result
  OUTPUT_VARIABLE configure_output
  ERROR_VARIABLE configure_error)
if(NOT configure_result EQUAL 0)
  message(FATAL_ERROR
      "consumer configure failed:\n${configure_output}\n${configure_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${CONSUMER_BUILD_DIR}"
          --target host_consumer cuda_consumer nondefault_host_consumer
                   nondefault_cuda_consumer large_consumer --parallel 4
  RESULT_VARIABLE build_result
  OUTPUT_VARIABLE build_output
  ERROR_VARIABLE build_error)
if(NOT build_result EQUAL 0)
  message(FATAL_ERROR
      "consumer build failed:\n${build_output}\n${build_error}")
endif()

foreach(executable host_consumer cuda_consumer nondefault_host_consumer
                  nondefault_cuda_consumer large_consumer)
  execute_process(
    COMMAND "${CONSUMER_BUILD_DIR}/${executable}"
    RESULT_VARIABLE run_result
    OUTPUT_VARIABLE run_output
    ERROR_VARIABLE run_error)
  if(NOT run_result EQUAL 0)
    message(FATAL_ERROR
        "${executable} failed (${run_result}):\n${run_output}\n${run_error}")
  endif()
  message(STATUS "${run_output}")
endforeach()
