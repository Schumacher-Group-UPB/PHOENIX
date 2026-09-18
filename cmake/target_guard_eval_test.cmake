# --- C1 phase: guard evaluation unit test ---
#
# PHOENIX_guard_eval_test — host-only unit harness for the C1 subplan-05 guard
# evaluator (include/system/definition/guard_eval.hpp +
# source/system/definition/guard_eval.cpp). Asserts parameter/envelope/matrix
# leaves, the and/or/not combinators, guard-to-guard references, the -dense
# matrix-presence override and the built-in systems' guards.
#
# No CUDA, no Vulkan: it links phoenix_dsl_parser for the shared datatype-catalog
# helpers plus the system parser and the active-system holder. Built only when
# ENABLE_TESTS=ON.

if(ENABLE_TESTS)

add_executable(PHOENIX_guard_eval_test
    "${PROJECT_SOURCE_DIR}/tests/system/guard_eval_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/system_parser.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/guard_eval.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/active_system.cpp"
)

target_include_directories(PHOENIX_guard_eval_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/system"   # generated: systems_gen.hpp (embedded built-ins)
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

endif() # ENABLE_TESTS
