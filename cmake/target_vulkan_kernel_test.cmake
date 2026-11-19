if(PHOENIX_BACKEND_VULKAN AND ENABLE_TESTS)

add_executable(PHOENIX_vulkan_kernel_test
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vulkan_kernel_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_context.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_vma_impl.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_allocation_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/buffer_vulkan.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/buffer.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_kernel_layout.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
)

target_sources(PHOENIX_vulkan_kernel_test PRIVATE
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_kernel_program.cpp"
)

target_include_directories(PHOENIX_vulkan_kernel_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(PHOENIX_vulkan_kernel_test PRIVATE
    PHOENIX::vulkan_deps
    nlohmann_json::nlohmann_json
    phoenix_dsl_parser
)

target_compile_definitions(PHOENIX_vulkan_kernel_test PRIVATE
    PHOENIX_SLANGC="$<TARGET_FILE:slangc>"
    PHOENIX_PRELUDE_DIR="${PROJECT_SOURCE_DIR}/include/dsl/prelude"
    PHOENIX_TEST_DIR="${CMAKE_BINARY_DIR}/vulkan_kernel_test"
)
add_dependencies(PHOENIX_vulkan_kernel_test slangc)
add_prettycmd_definitions(PHOENIX_vulkan_kernel_test)

target_compile_features(PHOENIX_vulkan_kernel_test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(PHOENIX_vulkan_kernel_test PRIVATE /EHsc /Zc:preprocessor)
endif()

set(_vulkan_runtime_dir "${RUNTIME_DIR}/vulkan")
set_target_properties(PHOENIX_vulkan_kernel_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_vulkan_runtime_dir}"
)

endif()
