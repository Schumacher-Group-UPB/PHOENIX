if(ENABLE_TESTS)

# Host-only: FileHandler's async write path plus the matrix I/O hub. Needs the
# logging and CLI helpers filehandler.cpp calls, but no backend or device.
add_executable(PHOENIX_filehandler_test
    "${PROJECT_SOURCE_DIR}/tests/system/filehandler_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/filehandler.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
)

target_include_directories(PHOENIX_filehandler_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_filehandler_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_system_test_dir "${RUNTIME_DIR}/system")
set_target_properties(PHOENIX_filehandler_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_system_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_system_test_dir}"
)

endif()
