# -------------------------------------------------------------------
# ---------------- Mandatory choice:  BUILD_ARCH = gpu ---------------
# -------------------------------------------------------------------
# Only CUDA (GPU) builds remain. BUILD_ARCH=cpu was removed with the
# CPU/OpenMP backend (subplan 02). BUILD_ARCH is kept as a cache option
# only so existing -DBUILD_ARCH=gpu invocations keep working; passing
# "cpu" is a configuration error.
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
        "The CPU/OpenMP backend was removed in subplan 02; only 'gpu' builds exist.\n")
endif()

if(MSVC)
    # Completely override the Release flags
    set(CMAKE_CXX_FLAGS_RELEASE "/Od /MD /W1 /EHsc" CACHE STRING "" FORCE)
    set(CMAKE_CUDA_FLAGS_RELEASE "-O0" CACHE STRING "" FORCE)
endif()

# -------------------------------------------------------------------
# ------------------------ User options -----------------------------
# -------------------------------------------------------------------
set(ARCH "none" CACHE STRING "CUDA arch: none | all | <smNumber>")
set_property(CACHE ARCH PROPERTY STRINGS none all 50 52 60 61 70 72 75 80 86 89 90 100 120)

set(PRECISION "fp32" CACHE STRING "Precision: fp32 | fp64")
set_property(CACHE PRECISION PROPERTY STRINGS fp32 fp64)

set(PRETTYCMD "all" CACHE STRING "Pretty CMD: all | colors | symbols | none")
set_property(CACHE PRETTYCMD PROPERTY STRINGS all colors symbols none)

option(SFML "Enable SFML+ImGui renderer" OFF)
option(SFML_STATIC "Use static linking for sfml" OFF)

# JIT/DSL phase (B234, subplan 11+): build the Slang toolchain (slangc via
# FetchContent), the DSL parser library and the JIT kernel runtime. REQUIRED
# since subplan 15: the solver's kernels are compiled at runtime from the DSL
# sources (D-22: JIT replaces AOT entirely), so a build without the DSL cannot
# run any simulation.
option(PHOENIX_DSL "Build the Slang DSL toolchain + JIT kernel runtime" ON)
if(NOT PHOENIX_DSL)
    message(FATAL_ERROR
        "\nConfig error: PHOENIX_DSL=OFF is no longer supported.\n"
        "Subplan 15 retired the hand-written AOT kernels (D-22); the solver runs\n"
        "only on JIT-compiled DSL kernels. Configure with -DPHOENIX_DSL=ON.\n")
endif()

if(SFML_STATIC AND NOT SFML)
    message(WARNING "SFML_STATIC=ON has no effect when SFML=OFF")
endif()

set(RUNTIME_DIR "${PROJECT_SOURCE_DIR}/bin" CACHE PATH "Where to put built executables")
