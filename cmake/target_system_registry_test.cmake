if(ENABLE_TESTS)

set(PHOENIX_REGISTRY_TEST_SUPPORT_SOURCES
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_declarations.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_validate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_attributes.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/builtin_scalars.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/system_values.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/parameter_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_edit.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/patch_hierarchy.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_spec.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_runstring.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/system_units.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/units.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_catalog.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/cli/cli_common.cpp"
)

add_executable(PHOENIX_system_registry_test
    "${PROJECT_SOURCE_DIR}/tests/system/system_registry_test.cpp"
    ${PHOENIX_REGISTRY_TEST_SUPPORT_SOURCES}
)

target_include_directories(PHOENIX_system_registry_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

set_target_properties(PHOENIX_system_registry_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_system_registry_test PRIVATE
    phoenix_dsl_parser
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_system_registry_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
