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
