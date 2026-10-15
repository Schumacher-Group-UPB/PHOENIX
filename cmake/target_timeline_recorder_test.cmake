if(ENABLE_TESTS)

add_executable(PHOENIX_timeline_recorder_test
    "${PROJECT_SOURCE_DIR}/tests/system/timeline_recorder_test.cpp"
)

target_include_directories(PHOENIX_timeline_recorder_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

set_target_properties(PHOENIX_timeline_recorder_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_timeline_recorder_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
