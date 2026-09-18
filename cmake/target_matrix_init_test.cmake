# --- C1 phase: layered matrix initialization unit test ---
#
# PHOENIX_matrix_init_test — host-only unit harness for the C1 subplan-04
# layered init evaluator + file read/interpolation
# (include/system/definition/matrix_init.hpp +
# source/system/definition/matrix_init.cpp). Exercises every layer kind
# (default/empty/random/envelope/copy/file), deterministic random init and the
# npy/ash/txt read + grid resampling.
#
# No CUDA, no Vulkan. Built only when ENABLE_TESTS=ON.

if(ENABLE_TESTS)

add_executable(PHOENIX_matrix_init_test
    "${PROJECT_SOURCE_DIR}/tests/system/matrix_init_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/definition/matrix_init.cpp"
)

target_include_directories(PHOENIX_matrix_init_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_matrix_init_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_matrix_init_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif() # ENABLE_TESTS
