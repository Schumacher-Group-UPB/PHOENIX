if(ENABLE_TESTS)

# Runs the built executable fused and sequential on a zero boundary (GPU) and checks them against an RK4 reference, edge cells included;
# skipped with a notice when the executable or a device is missing.
add_executable(PHOENIX_fused_wall_test
    "${PROJECT_SOURCE_DIR}/tests/solver/fused_wall_test.cpp"
)

target_include_directories(PHOENIX_fused_wall_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

target_compile_definitions(PHOENIX_fused_wall_test PRIVATE
    PHOENIX_TEST_EXE="${RUNTIME_DIR}/${EXE_NAME}"
)

set_target_properties(PHOENIX_fused_wall_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_solver_test_dir "${RUNTIME_DIR}/solver")
set_target_properties(PHOENIX_fused_wall_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_solver_test_dir}"
)

endif()
