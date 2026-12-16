if(ENABLE_TESTS)

add_executable(PHOENIX_sources_staging_test
    "${PROJECT_SOURCE_DIR}/tests/gui/sources_staging_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/envelope_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_declarations.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser_validate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/parser_attributes.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/builtin_scalars.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
    "${PROJECT_SOURCE_DIR}/source/gui/envelope/envelope_model.cpp"
    "${PROJECT_SOURCE_DIR}/source/gui/envelope/envelope_panels.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_layers.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_parse.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_print.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_evaluate.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_expression.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_runstring.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope_presets.cpp"
    "${PROJECT_SOURCE_DIR}/source/analysis/observable_expr.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/units.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
)

target_include_directories(PHOENIX_sources_staging_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
    "${IMGUI_DIR}"
)

target_compile_definitions(PHOENIX_sources_staging_test PRIVATE SFML_RENDER)

set_target_properties(PHOENIX_sources_staging_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_sources_staging_test PRIVATE
    phoenix_dsl_parser
    SFML::Graphics
)

set(_gui_test_dir "${RUNTIME_DIR}/gui")
set_target_properties(PHOENIX_sources_staging_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_gui_test_dir}"
)

endif()
