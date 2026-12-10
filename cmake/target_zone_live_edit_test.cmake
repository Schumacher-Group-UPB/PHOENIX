if(ENABLE_TESTS)

# Host-only: the pure part of the live zone edit (move plan, selection following).
add_executable(PHOENIX_zone_live_edit_test
    "${PROJECT_SOURCE_DIR}/tests/gui/zone_live_edit_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_spec.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_edit.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/zone_runstring.cpp"
    "${PROJECT_SOURCE_DIR}/source/system/patch_hierarchy.cpp"
    "${PROJECT_SOURCE_DIR}/source/solver/iterator/scheme_specs.cpp"
)

target_include_directories(PHOENIX_zone_live_edit_test PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
)

target_compile_definitions(PHOENIX_zone_live_edit_test PRIVATE SFML_RENDER)

set_target_properties(PHOENIX_zone_live_edit_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED YES
)

set(_gui_test_dir "${RUNTIME_DIR}/gui")
set_target_properties(PHOENIX_zone_live_edit_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_gui_test_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_gui_test_dir}"
)

endif()
