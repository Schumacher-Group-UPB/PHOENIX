cmake_minimum_required(VERSION 3.25)
project(Phoenix LANGUAGES C CXX)
if(DEFINED ENV{PHOENIX_VERSION} AND NOT "$ENV{PHOENIX_VERSION}" STREQUAL "")
    set(PHOENIX_VERSION "$ENV{PHOENIX_VERSION}")
    set(PHOENIX_DEV_BUILD OFF)
else()
    string(TIMESTAMP DEV_TIMESTAMP "%Y%m%d%H%M%S" UTC)
    set(PHOENIX_VERSION "v0.0.0-development-${DEV_TIMESTAMP}")
    set(PHOENIX_DEV_BUILD ON)
endif()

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
include(cmake/vulkan.cmake)
include(cmake/sources.cmake)
include(cmake/embed_system_sources.cmake)
include(cmake/macros.cmake)

set(EXE_NAME "PHOENIX")
if(SFML)
    string(APPEND EXE_NAME "_GUI")
endif()
# Release packaging builds one binary per backend combination; the suffix keeps
# them distinct when extracted side by side (dev builds leave it empty).
set(PHOENIX_EXE_SUFFIX "" CACHE STRING "Suffix appended to the executable name (release packaging)")
string(APPEND EXE_NAME "${PHOENIX_EXE_SUFFIX}")

include(cmake/summary.cmake)
include(cmake/target_gpu.cmake)
include(cmake/target_dsl_prelude_test.cmake)
include(cmake/target_print_test.cmake)
include(cmake/target_dsl_nvrtc_spike.cmake)
include(cmake/dsl_parser.cmake)
include(cmake/target_dsl_parser_test.cmake)
include(cmake/target_system_parser_test.cmake)
include(cmake/target_system_registry_test.cmake)
include(cmake/target_matrix_registry_test.cmake)
include(cmake/target_matrix_init_test.cmake)
include(cmake/target_matrix_io_test.cmake)
include(cmake/target_phoenix_project_test.cmake)
include(cmake/target_envelope_registry_test.cmake)
include(cmake/target_guard_eval_test.cmake)
include(cmake/target_integrator_plan_test.cmake)
include(cmake/target_host_mirror_sync_test.cmake)
include(cmake/target_gather_batch_test.cmake)
include(cmake/target_vulkan_test.cmake)
include(cmake/target_vulkan_fft_test.cmake)
include(cmake/target_vulkan_kernel_test.cmake)
include(cmake/package.cmake)
