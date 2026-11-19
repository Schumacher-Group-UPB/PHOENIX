if(ENABLE_TESTS)

add_executable(PHOENIX_guard_eval_test
    "${PROJECT_SOURCE_DIR}/tests/system/guard_eval_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_declarations.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_validate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_attributes.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/builtin_scalars.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/guard_eval.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
)

target_include_directories(PHOENIX_guard_eval_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

set_target_properties(PHOENIX_guard_eval_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_guard_eval_test PRIVATE
    phoenix_dsl_parser
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_guard_eval_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
