if(ENABLE_TESTS)

add_executable(PHOENIX_integrator_plan_test
    "${PROJECT_SOURCE_DIR}/tests/solver/integrator_plan_test.cpp"
)

target_include_directories(PHOENIX_integrator_plan_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_integrator_plan_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_integrator_test_dir "${RUNTIME_DIR}/solver")
set_target_properties(PHOENIX_integrator_plan_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_integrator_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_integrator_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_integrator_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_integrator_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_integrator_test_dir}"
)

endif()
