# --- C1 phase: declared envelope-slot registry unit test ---
#
# PHOENIX_envelope_registry_test - host-only unit harness for the C1 subplan-08
# EnvelopeRegistry (include/system/definition/envelope_registry.hpp +
# source/system/definition/envelope_registry.cpp). Asserts arbitrary slot count,
# temporal-slot discovery, target-set expansion via the matrix `group` tag, the
# per-target polarization filter, multi-slot stacking and the built-in slot sets.
#
# No CUDA, no Vulkan: it links phoenix_dsl_parser for the shared datatype-catalog
# helpers plus the system parser, the active-system holder and the Envelope
# implementation. Built only when ENABLE_TESTS=ON.

if(ENABLE_TESTS)

add_executable(PHOENIX_envelope_registry_test
    "${PROJECT_SOURCE_DIR}/tests/system/envelope_registry_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/envelope_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/envelope.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
)

target_include_directories(PHOENIX_envelope_registry_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"   # generated: systems_gen.hpp (embedded built-ins)
)

set_target_properties(PHOENIX_envelope_registry_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_envelope_registry_test PRIVATE
    phoenix_dsl_parser
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_envelope_registry_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif() # ENABLE_TESTS
