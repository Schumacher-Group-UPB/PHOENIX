if(ENABLE_TESTS)

# Host-only: the Properties window spec against the parameter registry of every built-in system.
add_executable(PHOENIX_property_spec_test
    "${PROJECT_SOURCE_DIR}/tests/gui/property_spec_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/gui/core/property_spec.cpp"
    "${PROJECT_SOURCE_DIR}/source/gui/core/launch_compose.cpp"
    ${PHOENIX_REGISTRY_TEST_SUPPORT_SOURCES}
)

target_include_directories(PHOENIX_property_spec_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"
)

target_compile_definitions(PHOENIX_property_spec_test PRIVATE SFML_RENDER)

set_target_properties(PHOENIX_property_spec_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_property_spec_test PRIVATE
    phoenix_dsl_parser
)

set(_gui_test_dir "${RUNTIME_DIR}/gui")
set_target_properties(PHOENIX_property_spec_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_gui_test_dir}"
)

endif()
