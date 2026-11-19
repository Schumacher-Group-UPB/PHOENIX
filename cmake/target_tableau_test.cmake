if(ENABLE_TESTS)

add_executable(PHOENIX_tableau_test
    "${PROJECT_SOURCE_DIR}/tests/solver/tableau_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/solver/iterator/scheme_specs.cpp"
)

target_include_directories(PHOENIX_tableau_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_tableau_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_tableau_test_dir "${RUNTIME_DIR}/solver")
set_target_properties(PHOENIX_tableau_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_tableau_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_tableau_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_tableau_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_tableau_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_tableau_test_dir}"
)

endif()
