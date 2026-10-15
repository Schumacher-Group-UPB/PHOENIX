if(ENABLE_TESTS)

add_executable(PHOENIX_envelope_emitter_test
    "${PROJECT_SOURCE_DIR}/tests/dsl/envelope/envelope_emitter_test.cpp"
)

target_include_directories(PHOENIX_envelope_emitter_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_BINARY_DIR}/dsl"
)

set_target_properties(PHOENIX_envelope_emitter_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

target_link_libraries(PHOENIX_envelope_emitter_test PRIVATE
    phoenix_dsl_parser
)

set(_dsl_test_dir "${RUNTIME_DIR}/dsl")
set_target_properties(PHOENIX_envelope_emitter_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_dsl_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_dsl_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_dsl_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_dsl_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_dsl_test_dir}"
)

endif()
