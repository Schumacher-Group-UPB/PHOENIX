if(ENABLE_TESTS)

# Host-only: the `--screenshot` clause parser and the CLI token helpers it uses.
add_executable(PHOENIX_screenshot_directive_test
    "${PROJECT_SOURCE_DIR}/tests/system/screenshot_directive_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/cli/parse_screenshot.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/cli/cli_common.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
)

target_include_directories(PHOENIX_screenshot_directive_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_screenshot_directive_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_screenshot_directive_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
