if(ENABLE_TESTS)

# Host-only: EventTimeline unit checks, plus end-to-end `at` landing checks that run the built
# executable (skipped with a notice when it does not exist yet).
add_executable(PHOENIX_event_timeline_test
    "${PROJECT_SOURCE_DIR}/tests/system/event_timeline_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/event_timeline.cpp"
)

target_include_directories(PHOENIX_event_timeline_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

target_compile_definitions(PHOENIX_event_timeline_test PRIVATE
    PHOENIX_TEST_EXE="${RUNTIME_DIR}/${EXE_NAME}"
)

set_target_properties(PHOENIX_event_timeline_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_event_timeline_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
