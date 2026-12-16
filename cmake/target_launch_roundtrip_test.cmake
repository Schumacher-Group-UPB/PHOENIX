if(ENABLE_TESTS)

# Host-only: serialise / re-parse / serialise of the launch clauses the Setup window composes. Runs the
# built executable with --test-runstring-roundtrip (skipped with a notice when it does not exist yet).
add_executable(PHOENIX_launch_roundtrip_test
    "${PROJECT_SOURCE_DIR}/tests/system/launch_roundtrip_test.cpp"
)

target_include_directories(PHOENIX_launch_roundtrip_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

target_compile_definitions(PHOENIX_launch_roundtrip_test PRIVATE
    PHOENIX_TEST_EXE="${RUNTIME_DIR}/${EXE_NAME}"
)

set_target_properties(PHOENIX_launch_roundtrip_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_launch_roundtrip_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
