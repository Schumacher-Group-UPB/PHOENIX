if(ENABLE_TESTS)

# Host-only: the value rules of the number-field drag and increment arrows.
add_executable(PHOENIX_drag_step_test
    "${PROJECT_SOURCE_DIR}/tests/gui/drag_step_test.cpp"
)

target_include_directories(PHOENIX_drag_step_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

set_target_properties(PHOENIX_drag_step_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_gui_test_dir "${RUNTIME_DIR}/gui")
set_target_properties(PHOENIX_drag_step_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_gui_test_dir}"
)

endif()
