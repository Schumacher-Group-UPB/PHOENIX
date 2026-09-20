# --- C1 phase: system-derived ParameterRegistry unit test ---
#
# PHOENIX_system_registry_test — host-only unit harness for the registry that
# C1 subplan 03 synthesizes from a parsed SystemDocument
# (include/system/parameter_registry.hpp :: systemParameters). Asserts the
# descriptor set/defaults match the declared system parameters and that derived
# formulas evaluate.
#
# No CUDA, no Vulkan: it links phoenix_dsl_parser for the shared datatype-catalog
# helpers plus the system parser and the active-system holder. Built only when
# ENABLE_TESTS=ON.

if(ENABLE_TESTS)

add_executable(PHOENIX_system_registry_test
    "${PROJECT_SOURCE_DIR}/tests/system/system_registry_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_catalog.cpp"
    # ParameterRegistry::all() (generalParameters) references the print logging
    # module through the --backend/--rngEngine/--precision setters.
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
)

target_include_directories(PHOENIX_system_registry_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"   # generated: systems_gen.hpp (embedded built-ins)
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

endif() # ENABLE_TESTS
