if(ENABLE_TESTS)

add_executable(PHOENIX_units_test
    "${PROJECT_SOURCE_DIR}/tests/system/units_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/units.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_declarations.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_validate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_attributes.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/builtin_scalars.cpp"
)

target_include_directories(PHOENIX_units_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

set_target_properties(PHOENIX_units_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_units_test PRIVATE
    phoenix_dsl_parser
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_units_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
