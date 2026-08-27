# --- B234 subplan 21: Vulkan context/buffer smoke test ---
#
# PHOENIX_vulkan_test — a standalone HOST-compiled executable that brings up
# VK::Context on the real machine and round-trips a BufferVulkan. It exists so
# the backend can be proven to initialize without building or running the whole
# solver (which still has no Vulkan dispatcher).
#
# Built only when PHOENIX_BACKEND_VULKAN=ON and ENABLE_TESTS=ON.

if(PHOENIX_BACKEND_VULKAN AND ENABLE_TESTS)

add_executable(PHOENIX_vulkan_test
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vulkan_context_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_context.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_vma_impl.cpp"
    # BufferVulkan publishes every allocation to the address -> VkBuffer registry.
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_allocation_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/buffer_vulkan.cpp"
    # BufferVulkan derives from BufferBase, whose host mirror / persistence
    # protocol lives in the backend-neutral source/backend/buffer.cpp.
    "${PROJECT_SOURCE_DIR}/source/backend/buffer.cpp"
    # Reflection -> descriptor/push-constant layout. Pure JSON parsing, no device
    # needed, so its checks run alongside the context/buffer ones.
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_kernel_layout.cpp"
    # BufferVulkan reports allocation failures through the project's pretty
    # console output, exactly like BufferCUDA does.
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
)

target_include_directories(PHOENIX_vulkan_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(PHOENIX_vulkan_test PRIVATE PHOENIX::vulkan_deps nlohmann_json::nlohmann_json)

# include/core/types.hpp reaches this target through misc/commandline_io.hpp.
# It is host-compiler safe, but it still needs the CUDA headers and the same
# thrust ABI setting the main binary uses (see target_gpu.cmake).
find_package(CUDAToolkit REQUIRED)
target_link_libraries(PHOENIX_vulkan_test PRIVATE CUDA::cudart)
target_compile_definitions(PHOENIX_vulkan_test PRIVATE
    THRUST_DISABLE_ABI_NAMESPACE
    THRUST_IGNORE_ABI_NAMESPACE_ERROR
)
add_prettycmd_definitions(PHOENIX_vulkan_test)

target_compile_features(PHOENIX_vulkan_test PRIVATE cxx_std_20)
if(MSVC)
    # /Zc:preprocessor mirrors the Release flags in cmake/options.cmake: CUDA
    # >= 13 CCCL headers require the conforming preprocessor.
    target_compile_options(PHOENIX_vulkan_test PRIVATE /EHsc /Zc:preprocessor)
endif()

set(_vulkan_runtime_dir "${RUNTIME_DIR}/vulkan")
set_target_properties(PHOENIX_vulkan_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY                "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE        "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG          "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${_vulkan_runtime_dir}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL     "${_vulkan_runtime_dir}"
)

endif() # PHOENIX_BACKEND_VULKAN AND ENABLE_TESTS
