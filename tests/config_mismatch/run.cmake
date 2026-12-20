# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

if(NOT DEFINED CU_MANAGED_BUILD_DIR)
  message(FATAL_ERROR "CU_MANAGED_BUILD_DIR is required")
endif()
if(NOT DEFINED SOURCE_DIR)
  message(FATAL_ERROR "SOURCE_DIR is required")
endif()
if(NOT DEFINED BINARY_DIR)
  message(FATAL_ERROR "BINARY_DIR is required")
endif()

file(REMOVE_RECURSE "${BINARY_DIR}")

execute_process(
  COMMAND "${CMAKE_COMMAND}"
          -S "${SOURCE_DIR}"
          -B "${BINARY_DIR}"
          -Dcu_managed_DIR=${CU_MANAGED_BUILD_DIR}
          -DCMAKE_PREFIX_PATH=${CU_MANAGED_BUILD_DIR}
  RESULT_VARIABLE configure_result
  OUTPUT_VARIABLE configure_output
  ERROR_VARIABLE configure_error)
if(NOT configure_result EQUAL 0)
  message(FATAL_ERROR
      "configuration failed:\n${configure_output}\n${configure_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${BINARY_DIR}" --target shared_match
  RESULT_VARIABLE shared_match_build_result
  OUTPUT_VARIABLE shared_match_output
  ERROR_VARIABLE shared_match_error)
if(NOT shared_match_build_result EQUAL 0)
  message(FATAL_ERROR
      "shared-library configuration anchor failed to link:\n"
      "${shared_match_output}\n${shared_match_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${BINARY_DIR}" --target public_match
  RESULT_VARIABLE public_match_build_result
  OUTPUT_VARIABLE public_match_output
  ERROR_VARIABLE public_match_error)
if(NOT public_match_build_result EQUAL 0)
  message(FATAL_ERROR
      "public-header matching configurations failed to link:\n"
      "${public_match_output}\n${public_match_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${BINARY_DIR}" --target public_mismatch
  RESULT_VARIABLE public_mismatch_build_result
  OUTPUT_VARIABLE public_mismatch_output
  ERROR_VARIABLE public_mismatch_error)
if(public_mismatch_build_result EQUAL 0)
  message(FATAL_ERROR
      "public-header mismatched configurations unexpectedly linked:\n"
      "${public_mismatch_output}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${BINARY_DIR}" --target canonical_match
  RESULT_VARIABLE match_build_result
  OUTPUT_VARIABLE match_output
  ERROR_VARIABLE match_error)
if(NOT match_build_result EQUAL 0)
  message(FATAL_ERROR
      "canonical-equivalent configurations failed to link:\n"
      "${match_output}\n${match_error}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${BINARY_DIR}" --target link_mismatch
  RESULT_VARIABLE mismatch_build_result
  OUTPUT_VARIABLE mismatch_output
  ERROR_VARIABLE mismatch_error)
if(mismatch_build_result EQUAL 0)
  message(FATAL_ERROR
      "mismatched configurations unexpectedly linked:\n${mismatch_output}")
endif()

message(STATUS "mismatched configurations were rejected at link time")
