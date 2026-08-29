# -------------------------------------------------------------------
# ---------------- Mandatory choice:  BUILD_ARCH = gpu ---------------
# -------------------------------------------------------------------
# Only CUDA (GPU) builds remain. BUILD_ARCH=cpu was removed with the
# CPU/OpenMP backend. BUILD_ARCH is kept as a cache option only so existing
# -DBUILD_ARCH=gpu invocations keep working; passing "cpu" is a configuration
# error.
set(BUILD_ARCH "gpu" CACHE STRING "gpu")
set_property(CACHE BUILD_ARCH PROPERTY STRINGS gpu)

if(BUILD_ARCH STREQUAL "")
    message(FATAL_ERROR
        "\nConfig error: BUILD_ARCH is not set.\n"
        "Configure with   cmake -DBUILD_ARCH=gpu  …\n")
endif()

if(NOT BUILD_ARCH STREQUAL "gpu")
    message(FATAL_ERROR
        "\nConfig error: BUILD_ARCH='${BUILD_ARCH}' is no longer supported.\n"
        "The CPU/OpenMP backend was removed; only 'gpu' builds exist.\n")
endif()

if(MSVC)
    # Completely override the Release flags. /Zc:preprocessor (standard-conforming
    # preprocessor) is required by CUDA >= 13 thrust/cccl when the host compiler
    # pulls the CUDA headers (same flag nvcc already passes via -Xcompiler).
    set(CMAKE_CXX_FLAGS_RELEASE "/Od /MD /W1 /EHsc /Zc:preprocessor" CACHE STRING "" FORCE)
    set(CMAKE_CUDA_FLAGS_RELEASE "-O0" CACHE STRING "" FORCE)
endif()

# -------------------------------------------------------------------
# ------------------------ User options -----------------------------
# -------------------------------------------------------------------
set(ARCH "none" CACHE STRING "CUDA arch: none | all | <smNumber>")
set_property(CACHE ARCH PROPERTY STRINGS none all 50 52 60 61 70 72 75 80 86 89 90 100 120)

# Legacy option, kept only so existing -DPRECISION=... invocations keep
# configuring. The host side is ALWAYS fp64 now (include/core/types.hpp) and
# the device precision is chosen at runtime via --precision fp16|fp32|fp64, so
# PRECISION has no functional effect on the build.
set(PRECISION "fp32" CACHE STRING "Legacy: no longer affects the build (host is always fp64; device precision is runtime --precision)")
set_property(CACHE PRECISION PROPERTY STRINGS fp32 fp64)

set(PRETTYCMD "all" CACHE STRING "Pretty CMD: all | colors | symbols | none")
set_property(CACHE PRETTYCMD PROPERTY STRINGS all colors symbols none)

option(SFML "Enable SFML+ImGui renderer" OFF)
option(SFML_STATIC "Use static linking for sfml" OFF)

# JIT/DSL phase: build the Slang toolchain (slangc via FetchContent), the DSL
# parser library and the JIT kernel runtime. REQUIRED: the solver's kernels are
# compiled at runtime from the DSL sources (JIT replaces AOT entirely), so a
# build without the DSL cannot run any simulation.
option(PHOENIX_DSL "Build the Slang DSL toolchain + JIT kernel runtime" ON)
if(NOT PHOENIX_DSL)
    message(FATAL_ERROR
        "\nConfig error: PHOENIX_DSL=OFF is no longer supported.\n"
        "The hand-written AOT kernels are retired; the solver runs only on\n"
        "JIT-compiled DSL kernels. Configure with -DPHOENIX_DSL=ON.\n")
endif()

# B234 subplan 21: the headless Vulkan compute backend. OFF by default, because
# ON pulls four extra FetchContent dependencies (Vulkan-Headers, volk, VMA,
# VMA-Hpp) that an ordinary CUDA-only build has no use for. No Vulkan SDK
# install is required either way — the loader ships with the driver and volk
# resolves it at runtime.
option(PHOENIX_BACKEND_VULKAN "Build the headless Vulkan compute backend" OFF)

# The CUDA compute backend. Default ON so existing invocations build CUDA
# unchanged; set -DPHOENIX_BACKEND_CUDA=OFF for a Vulkan-only build (requires
# PHOENIX_BACKEND_VULKAN=ON). OFF means no nvcc and no CUDA toolkit at all: the
# CUDA sources under source/backend/cuda/ are excluded and the DSL JIT runs the
# slangc -> SPIR-V path only.
option(PHOENIX_BACKEND_CUDA "Build the CUDA compute backend" ON)

if(NOT PHOENIX_BACKEND_CUDA AND NOT PHOENIX_BACKEND_VULKAN)
    message(FATAL_ERROR
        "\nConfig error: no compute backend enabled.\n"
        "Enable at least one of -DPHOENIX_BACKEND_CUDA=ON or -DPHOENIX_BACKEND_VULKAN=ON.\n")
endif()

# Verification executables (PHOENIX_dsl_parser_test, PHOENIX_vulkan_*, ...). OFF
# by default so a production build produces the solver and nothing else; each
# target is ALSO gated by the feature it exercises, so -DENABLE_TESTS=ON alone
# does not drag in Vulkan. PHOENIX_dsl_parser_test is the standing DSL
# regression gate, so turn this on whenever you change the DSL or the emitter.
option(ENABLE_TESTS "Build the test / verification executables" OFF)

if(SFML_STATIC AND NOT SFML)
    message(WARNING "SFML_STATIC=ON has no effect when SFML=OFF")
endif()

set(RUNTIME_DIR "${PROJECT_SOURCE_DIR}/bin" CACHE PATH "Where to put built executables")
