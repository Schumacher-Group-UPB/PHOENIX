if(ENABLE_TESTS)

# Host-only: the layout choice of the editor header and the top bar at narrow widths.
add_executable(PHOENIX_bar_fit_test
    "${PROJECT_SOURCE_DIR}/tests/gui/bar_fit_test.cpp"
)

target_include_directories(PHOENIX_bar_fit_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_bar_fit_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_gui_test_dir "${RUNTIME_DIR}/gui")
set_target_properties(PHOENIX_bar_fit_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_gui_test_dir}"
)

endif()
