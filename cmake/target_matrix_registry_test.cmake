# --- C1 phase: declared matrix registry unit test ---
#
# PHOENIX_matrix_registry_test — host-only unit harness for the C1 subplan-04
# MatrixRegistry (include/system/definition/matrix_registry.hpp +
# source/system/definition/matrix_registry.cpp). Asserts the declared-slot set,
# the ordered `state` component list, the synthesized envelope init layers and
# the allocation gate.
#
# No CUDA, no Vulkan: it links phoenix_dsl_parser for the shared datatype-catalog
# helpers plus the system parser and the active-system holder. Built only when
# ENABLE_TESTS=ON.

if(ENABLE_TESTS)

add_executable(PHOENIX_matrix_registry_test
    "${PROJECT_SOURCE_DIR}/tests/system/matrix_registry_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/matrix_registry.cpp"
    # The output-token glob matcher (subplan 18) reuses CLIO::globMatch; the
    # commandline helpers reference the print logging module.
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
)

target_include_directories(PHOENIX_matrix_registry_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"   # generated: systems_gen.hpp (embedded built-ins)
)

set_target_properties(PHOENIX_matrix_registry_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_matrix_registry_test PRIVATE
    phoenix_dsl_parser
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_matrix_registry_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif() # ENABLE_TESTS
