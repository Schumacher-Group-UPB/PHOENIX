set(BUILD_ARCH "gpu" CACHE STRING "gpu")
set_property(CACHE BUILD_ARCH PROPERTY STRINGS gpu)

if(NOT BUILD_ARCH STREQUAL "gpu")
    message(FATAL_ERROR
        "\nConfig error: BUILD_ARCH='${BUILD_ARCH}' is no longer supported.\n"
        "The CPU/OpenMP backend was removed; only 'gpu' builds exist.\n")
endif()

if(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "/Od /MD /W1 /EHsc /Zc:preprocessor" CACHE STRING "" FORCE)
    set(CMAKE_CUDA_FLAGS_RELEASE "-O0" CACHE STRING "" FORCE)
endif()

set(ARCH "none" CACHE STRING "CUDA arch: none | all | <smNumber>")
set_property(CACHE ARCH PROPERTY STRINGS none all 50 52 60 61 70 72 75 80 86 89 90 100 120)

set(PRETTYCMD "all" CACHE STRING "Pretty CMD: all | colors | symbols | none")
set_property(CACHE PRETTYCMD PROPERTY STRINGS all colors symbols none)

option(SFML "Enable SFML+ImGui renderer" OFF)
option(SFML_STATIC "Use static linking for sfml" OFF)

set(THEME "PHOENIX" CACHE STRING "GUI theme: PHOENIX | spectrum")
set_property(CACHE THEME PROPERTY STRINGS PHOENIX spectrum)
if(NOT THEME STREQUAL "PHOENIX" AND NOT THEME STREQUAL "spectrum")
    message(FATAL_ERROR
        "\nConfig error: THEME='${THEME}' is not a known theme.\n"
        "Use -DTHEME=PHOENIX (default) or -DTHEME=spectrum.\n")
endif()

option(PHOENIX_DSL "Build the Slang DSL toolchain + JIT kernel runtime" ON)
if(NOT PHOENIX_DSL)
    message(FATAL_ERROR
        "\nConfig error: PHOENIX_DSL=OFF is no longer supported.\n"
        "The hand-written AOT kernels are retired; the solver runs only on\n"
        "JIT-compiled DSL kernels. Configure with -DPHOENIX_DSL=ON.\n")
endif()

option(PHOENIX_BACKEND_VULKAN "Build the headless Vulkan compute backend" OFF)

option(PHOENIX_BACKEND_CUDA "Build the CUDA compute backend" ON)

if(NOT PHOENIX_BACKEND_CUDA AND NOT PHOENIX_BACKEND_VULKAN)
    message(FATAL_ERROR
        "\nConfig error: no compute backend enabled.\n"
        "Enable at least one of -DPHOENIX_BACKEND_CUDA=ON or -DPHOENIX_BACKEND_VULKAN=ON.\n")
endif()

option(ENABLE_TESTS "Build the test / verification executables" OFF)

if(SFML_STATIC AND NOT SFML)
    message(WARNING "SFML_STATIC=ON has no effect when SFML=OFF")
endif()

set(RUNTIME_DIR "${PROJECT_SOURCE_DIR}/bin" CACHE PATH "Where to put built executables")
