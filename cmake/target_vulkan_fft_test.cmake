if(PHOENIX_BACKEND_VULKAN AND ENABLE_TESTS)

add_executable(PHOENIX_vulkan_fft_test
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vulkan_fft_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_context.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_vma_impl.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_allocation_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/buffer_vulkan.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/buffer.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/fft_vulkan.cpp"
    "${PROJECT_SOURCE_DIR}/source/compute/host/fft.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_progress.cpp"
    "${PROJECT_SOURCE_DIR}/source/misc/print_text.cpp"
)

target_include_directories(PHOENIX_vulkan_fft_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(PHOENIX_vulkan_fft_test PRIVATE PHOENIX::vulkan_deps PHOENIX::fftw PHOENIX::fftwf)
if(TARGET fftw3-build)
    add_dependencies(PHOENIX_vulkan_fft_test fftw3-build fftw3f-build)
endif()

add_prettycmd_definitions(PHOENIX_vulkan_fft_test)

target_compile_features(PHOENIX_vulkan_fft_test PRIVATE cxx_std_20)
if(MSVC)
    target_compile_options(PHOENIX_vulkan_fft_test PRIVATE /EHsc /Zc:preprocessor)
endif()

set(_vulkan_runtime_dir "${RUNTIME_DIR}/vulkan")
set_target_properties(PHOENIX_vulkan_fft_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_vulkan_runtime_dir}"
)

endif()
