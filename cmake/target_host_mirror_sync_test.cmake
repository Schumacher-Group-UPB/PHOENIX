if(ENABLE_TESTS)

add_executable(PHOENIX_host_mirror_sync_test
    "${PROJECT_SOURCE_DIR}/tests/solver/host_mirror_sync_test.cpp"
)

target_include_directories(PHOENIX_host_mirror_sync_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_host_mirror_sync_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_solver_test_dir "${RUNTIME_DIR}/solver")
set_target_properties(PHOENIX_host_mirror_sync_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_solver_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_solver_test_dir}"
)

endif()
