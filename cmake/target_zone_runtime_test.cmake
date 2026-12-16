if(ENABLE_TESTS)

# Runs the built executable fused and sequential on a periodic base with one x2 refinement zone (GPU) and checks them against each other and the NumPy reference fixtures;
# skipped with a notice when the executable or a device is missing.
add_executable(PHOENIX_zone_runtime_test
    "${PROJECT_SOURCE_DIR}/tests/solver/zone_runtime_test.cpp"
)

target_include_directories(PHOENIX_zone_runtime_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

target_compile_definitions(PHOENIX_zone_runtime_test PRIVATE
    PHOENIX_TEST_EXE="${RUNTIME_DIR}/${EXE_NAME}"
    PHOENIX_ZONE_RUNTIME_FIXTURES="${PROJECT_SOURCE_DIR}/tests/solver/zone_runtime_fixtures"
)

set_target_properties(PHOENIX_zone_runtime_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_solver_test_dir "${RUNTIME_DIR}/solver")
set_target_properties(PHOENIX_zone_runtime_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_solver_test_dir}"
)

endif()
