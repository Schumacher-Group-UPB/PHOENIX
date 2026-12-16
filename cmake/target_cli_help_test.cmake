if(ENABLE_TESTS)

# Host-only: every registry example must parse, and the help exports must be well formed.
# The example parse and the export checks run the built executable (skipped with a notice
# when it does not exist yet); the static checks need no device.
add_executable(PHOENIX_cli_help_test
    "${PROJECT_SOURCE_DIR}/tests/system/cli_help_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/cli/cli_unknown_flags.cpp"
    ${PHOENIX_REGISTRY_TEST_SUPPORT_SOURCES}
)

target_include_directories(PHOENIX_cli_help_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

target_compile_definitions(PHOENIX_cli_help_test PRIVATE
    PHOENIX_TEST_EXE="${RUNTIME_DIR}/${EXE_NAME}"
)

set_target_properties(PHOENIX_cli_help_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_cli_help_test PRIVATE
    phoenix_dsl_parser
    nlohmann_json::nlohmann_json
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_cli_help_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
