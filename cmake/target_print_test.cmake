# --- Console output: PHOENIX::print unit test ---
#
# PHOENIX_print_test — host-only, no CUDA/GUI/TTY required. Exercises the pure
# pieces of the print module (format() and renderStatus()) so the 5-line status
# layout, the runtime colour switch and the width truncation rule stay covered.
# Built only when ENABLE_TESTS=ON; compiles source/misc/print.cpp directly so it
# needs no link against the solver.

if(ENABLE_TESTS)

add_executable(PHOENIX_print_test
    "${PROJECT_SOURCE_DIR}/tests/print/print_render_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
)

target_include_directories(PHOENIX_print_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_print_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_compile_options(PHOENIX_print_test PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/std:c++20>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-std=c++20>
)

set(_print_runtime_dir "${RUNTIME_DIR}/print")
set_target_properties(PHOENIX_print_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_print_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_print_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_print_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_print_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_print_runtime_dir}"
)

endif() # ENABLE_TESTS
