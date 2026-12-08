if(ENABLE_TESTS)

# Host-only: zone grammar, coordinates, `auto` stacks, validation, atlas packing and transfer tables
# (compared with the NumPy reference fixtures in tests/system/zone_fixtures). The command-line checks run the
# built executable and are skipped with a notice when it does not exist yet.
add_executable(PHOENIX_zone_test
    "${PROJECT_SOURCE_DIR}/tests/system/zone_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_spec.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_edit.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_runstring.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/patch_hierarchy.cpp"
    "${PROJECT_SOURCE_DIR}/source/solver/iterator/scheme_specs.cpp"
)

target_include_directories(PHOENIX_zone_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

target_compile_definitions(PHOENIX_zone_test PRIVATE
    PHOENIX_TEST_EXE="${RUNTIME_DIR}/${EXE_NAME}"
    PHOENIX_ZONE_FIXTURES="${PROJECT_SOURCE_DIR}/tests/system/zone_fixtures"
)

set_target_properties(PHOENIX_zone_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_zone_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
