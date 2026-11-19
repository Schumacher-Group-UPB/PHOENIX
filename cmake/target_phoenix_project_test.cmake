if(ENABLE_TESTS)

# Host-only .phoenix round-trip test. Compiles phoenix_project.cpp directly with
# the miniz Zip backend so it needs no device, no solver and no CUDA.
add_executable(PHOENIX_phoenix_project_test
    "${PROJECT_SOURCE_DIR}/tests/system/phoenix_project_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/phoenix_project.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/phoenix_manifest.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/phoenix_matrix_members.cpp"
    "${miniz_SOURCE_DIR}/miniz.c"
    "${miniz_SOURCE_DIR}/miniz_zip.c"
    "${miniz_SOURCE_DIR}/miniz_tinfl.c"
    "${miniz_SOURCE_DIR}/miniz_tdef.c"
)

target_include_directories(PHOENIX_phoenix_project_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}"
    "${miniz_SOURCE_DIR}"
)

target_link_libraries(PHOENIX_phoenix_project_test PRIVATE nlohmann_json::nlohmann_json)

set_target_properties(PHOENIX_phoenix_project_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_phoenix_project_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
