# --- Vulkan device-FFT (VkFFT) verification test ---
#
# PHOENIX_vulkan_fft_test — a standalone HOST-compiled executable that runs
# FFTVulkan on the real device and checks it element-wise against
# Compute::Host::FFT (FFTW). It is separate from PHOENIX_vulkan_test so the
# context/buffer smoke test stays free of the glslang + FFTW link, and so the
# FFT can be proven before the Vulkan dispatcher exists to wire it up.
#
# Built only when PHOENIX_BACKEND_VULKAN=ON and ENABLE_TESTS=ON.

if(PHOENIX_BACKEND_VULKAN AND ENABLE_TESTS)

add_executable(PHOENIX_vulkan_fft_test
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vulkan_fft_test.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_context.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_vma_impl.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/vk_allocation_registry.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/buffer_vulkan.cpp"
    # BufferVulkan derives from BufferBase, whose host mirror / persistence
    # protocol lives in the backend-neutral source/backend/buffer.cpp.
    "${PROJECT_SOURCE_DIR}/source/backend/buffer.cpp"
    "${PROJECT_SOURCE_DIR}/source/backend/vulkan/fft_vulkan.cpp"
    # The FFTW reference the device result is compared against.
    "${PROJECT_SOURCE_DIR}/source/compute/host/fft.cpp"
    # BufferVulkan reports allocation failures through the project's pretty
    # console output, exactly like BufferCUDA does.
    "${PROJECT_SOURCE_DIR}/source/misc/commandline_io.cpp"
)

target_include_directories(PHOENIX_vulkan_fft_test PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(PHOENIX_vulkan_fft_test PRIVATE PHOENIX::vulkan_deps PHOENIX::fftw PHOENIX::fftwf)
if(TARGET fftw3-build)
    # The tarball fallback builds FFTW as an ExternalProject that is
    # EXCLUDE_FROM_ALL; without this the .lib does not exist at link time.
    add_dependencies(PHOENIX_vulkan_fft_test fftw3-build fftw3f-build)
endif()

# include/core/types.hpp reaches this target through compute/device/fft.hpp.
# It is host-compiler safe, but it still needs the CUDA headers and the same
# thrust ABI setting the main binary uses (see target_gpu.cmake).
find_package(CUDAToolkit REQUIRED)
target_link_libraries(PHOENIX_vulkan_fft_test PRIVATE CUDA::cudart)
target_compile_definitions(PHOENIX_vulkan_fft_test PRIVATE
    THRUST_DISABLE_ABI_NAMESPACE
    THRUST_IGNORE_ABI_NAMESPACE_ERROR
)
add_prettycmd_definitions(PHOENIX_vulkan_fft_test)

target_compile_features(PHOENIX_vulkan_fft_test PRIVATE cxx_std_20)
if(MSVC)
    # /Zc:preprocessor mirrors the Release flags in cmake/options.cmake: CUDA
    # >= 13 CCCL headers require the conforming preprocessor.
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

endif() # PHOENIX_BACKEND_VULKAN AND ENABLE_TESTS
