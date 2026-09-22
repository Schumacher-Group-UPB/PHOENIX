if(ENABLE_TESTS)

add_executable(PHOENIX_matrix_init_test
    "${PROJECT_SOURCE_DIR}/tests/system/matrix_init_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/matrix_init.cpp"
)

target_include_directories(PHOENIX_matrix_init_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_matrix_init_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_matrix_init_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
