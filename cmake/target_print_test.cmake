if(ENABLE_TESTS)

add_executable(PHOENIX_print_test
    "${PROJECT_SOURCE_DIR}/tests/print/print_render_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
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

endif()
