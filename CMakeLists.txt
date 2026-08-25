cmake_minimum_required(VERSION 3.25)
project(Phoenix LANGUAGES CXX)
if(DEFINED ENV{PHOENIX_VERSION} AND NOT "$ENV{PHOENIX_VERSION}" STREQUAL "")
    set(PHOENIX_VERSION "$ENV{PHOENIX_VERSION}")
    set(PHOENIX_DEV_BUILD OFF)
else()
    string(TIMESTAMP DEV_TIMESTAMP "%Y%m%d%H%M%S" UTC)
    set(PHOENIX_VERSION "v0.0.0-development-${DEV_TIMESTAMP}")
    set(PHOENIX_DEV_BUILD ON)
endif()

# Compile-time git commit hash for benchmark/regression metadata (decision D12).
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        OUTPUT_VARIABLE GIT_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()
if(NOT GIT_COMMIT)
    set(GIT_COMMIT "unknown")
endif()

include(FetchContent)
include(cmake/options.cmake)
include(cmake/dependencies.cmake)
# B234 subplan 21: Vulkan backend dependencies. Must precede sources.cmake,
# which decides whether source/backend/vulkan/ takes part in the build.
include(cmake/vulkan.cmake)
include(cmake/sources.cmake)
include(cmake/macros.cmake)

# Executable name: PHOENIX, or PHOENIX_GUI when built with the SFML+ImGui GUI.
#
# BUILD_ARCH and PRECISION deliberately do NOT appear any more. There has been no
# CPU backend since subplan 02, and PRECISION stopped affecting the build when the
# host became always-fp64 and the device precision became the runtime --precision
# — so `PHOENIX_gpu_fp32` and `PHOENIX_gpu_fp64` were two names for byte-identical
# binaries. SFML_STATIC is a linking detail, not a different program, so it does
# not change the name either.
set(EXE_NAME "PHOENIX")
if(SFML)
    string(APPEND EXE_NAME "_GUI")
endif()

include(cmake/summary.cmake)

include(cmake/target_gpu.cmake)

# B234 JIT/DSL phase: the prelude test harness (PHOENIX_dsl_prelude_test),
# built only when PHOENIX_DSL=ON and ENABLE_TESTS=ON. See cmake/target_dsl_prelude_test.cmake.
include(cmake/target_dsl_prelude_test.cmake)

# B234 JIT/DSL phase: the NVRTC pipeline spike (PHOENIX_dsl_nvrtc_spike,
# subplan 12), built only when PHOENIX_DSL=ON and ENABLE_TESTS=ON. See
# cmake/target_dsl_nvrtc_spike.cmake.
include(cmake/target_dsl_nvrtc_spike.cmake)

# B234 JIT/DSL phase: the DSL parser + skeleton LIBRARY (subplan 13), which the
# solver itself links and which is therefore NOT test-gated, plus its round-trip
# test (PHOENIX_dsl_parser_test), built only when PHOENIX_DSL=ON and
# ENABLE_TESTS=ON. See cmake/dsl_parser.cmake and cmake/target_dsl_parser_test.cmake.
include(cmake/dsl_parser.cmake)
include(cmake/target_dsl_parser_test.cmake)

# B234 subplan 21: the Vulkan context/buffer smoke test (PHOENIX_vulkan_test),
# built only when PHOENIX_BACKEND_VULKAN=ON and ENABLE_TESTS=ON. See cmake/target_vulkan_test.cmake.
include(cmake/target_vulkan_test.cmake)

# B234 subplan 21: the Vulkan device-FFT verification (PHOENIX_vulkan_fft_test),
# built only when PHOENIX_BACKEND_VULKAN=ON and ENABLE_TESTS=ON. See cmake/target_vulkan_fft_test.cmake.
include(cmake/target_vulkan_fft_test.cmake)

# DSL-kernel-on-Vulkan execution test (subplan 21): compiles PHOENIX DSL kernels
# to SPIR-V and runs them on the device; built only when PHOENIX_BACKEND_VULKAN=ON and ENABLE_TESTS=ON.
include(cmake/target_vulkan_kernel_test.cmake)
