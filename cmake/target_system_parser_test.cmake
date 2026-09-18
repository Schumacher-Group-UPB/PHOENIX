# --- C1 phase: system-file grammar + parser unit test ---
#
# PHOENIX_system_parser_test — host-only unit harness for the C1 system-file
# parser (include/system/definition/system_document.hpp +
# source/system/definition/system_parser.cpp). Validates the grammar, the
# collected-diagnostic error report and the cross-reference checks.
#
# No CUDA, no Vulkan: the parser is backend-neutral. It links
# phoenix_dsl_parser for the shared DSL datatype-catalog helpers
# (vectorTypeFromString / sameFamily / vectorRank). Built only when
# ENABLE_TESTS=ON.

if(ENABLE_TESTS)

add_executable(PHOENIX_system_parser_test
    "${PROJECT_SOURCE_DIR}/tests/system/system_parser_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
)

target_include_directories(PHOENIX_system_parser_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"   # generated: systems_gen.hpp (embedded built-ins)
)

set_target_properties(PHOENIX_system_parser_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_system_parser_test PRIVATE
    phoenix_dsl_parser
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_system_parser_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif() # ENABLE_TESTS
