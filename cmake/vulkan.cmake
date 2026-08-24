# --- B234 subplan 21: headless Vulkan compute backend dependencies ---
#
# Included from the root CMakeLists only when PHOENIX_BACKEND_VULKAN=ON.
# Produces one INTERFACE target, PHOENIX::vulkan_deps, that carries everything a
# translation unit under source/backend/vulkan/ needs: the four fetched
# dependencies plus the VULKAN_HPP_* / VMA_* configuration macros. Those macros
# MUST be identical in every TU that sees a Vulkan header (they change struct
# layouts and the dispatch mechanism), which is exactly why they live on a
# target instead of in a header — a header could be included before the macro.
#
# Deliberately NO `find_package(Vulkan)`: requiring an installed Vulkan SDK to
# build would be a regression for every user who only has a GPU driver. The
# headers come from Vulkan-Headers, the entry points are resolved at runtime by
# volk from the loader that ships with the driver.
#
# All four dependencies are fetched WITHOUT add_subdirectory (SOURCE_SUBDIR
# names a directory with no CMakeLists) and wrapped in targets defined here.
# That is not tidiness: Slang — already fetched by cmake/dsl.cmake — vendors its
# own Vulkan-Headers copy and defines the same `Vulkan::Headers` target, so
# configuring theirs is a hard target-name collision. Three of the four are
# header-only anyway, and volk is a single .c file.

if(PHOENIX_BACKEND_VULKAN)

# Pinned like the Slang toolchain in cmake/dsl.cmake: explicit tags, never a
# moving branch. Vulkan-Headers and volk are kept on the SAME SDK tag — volk's
# entry-point table is generated from the header revision.
set(VULKAN_HEADERS_GIT_TAG "vulkan-sdk-1.4.328.1" CACHE STRING "Pin the Vulkan-Headers release to fetch")
set(VOLK_GIT_TAG           "vulkan-sdk-1.4.328.1" CACHE STRING "Pin the volk release to fetch")
set(VMA_GIT_TAG            "v3.4.0"               CACHE STRING "Pin the VulkanMemoryAllocator release to fetch")
set(VMA_HPP_GIT_TAG        "v3.4.0+2"             CACHE STRING "Pin the VulkanMemoryAllocator-Hpp release to fetch")

FetchContent_Declare(vulkan_headers
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG        ${VULKAN_HEADERS_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
    SOURCE_SUBDIR  "phoenix-headers-only"
)
FetchContent_Declare(volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG        ${VOLK_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
    SOURCE_SUBDIR  "phoenix-headers-only"
)
FetchContent_Declare(vma
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        ${VMA_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
    SOURCE_SUBDIR  "phoenix-headers-only"
)
FetchContent_Declare(vma_hpp
    GIT_REPOSITORY https://github.com/YaaZ/VulkanMemoryAllocator-Hpp.git
    GIT_TAG        ${VMA_HPP_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
    SOURCE_SUBDIR  "phoenix-headers-only"
)
FetchContent_MakeAvailable(vulkan_headers volk vma vma_hpp)

# The C loader. Compiled here rather than via volk's own CMakeLists so it is
# guaranteed to see OUR pinned Vulkan-Headers and not Slang's vendored copy.
add_library(phoenix_volk STATIC "${volk_SOURCE_DIR}/volk.c")
target_include_directories(phoenix_volk PUBLIC "${vulkan_headers_SOURCE_DIR}/include" "${volk_SOURCE_DIR}")
# Deliberately NO VK_USE_PLATFORM_WIN32_KHR: this backend is headless, so the
# WSI entry points are dead weight — and defining it makes volk.h pull in
# <windows.h> with its own WIN32_LEAN_AND_MEAN, which then breaks CUDA's nvtx
# headers in any TU that includes both (buffer_vulkan.cpp does, via
# misc/commandline_io.hpp). volk.c reaches LoadLibrary without windows.h.

add_library(phoenix_vulkan_deps INTERFACE)
add_library(PHOENIX::vulkan_deps ALIAS phoenix_vulkan_deps)
target_link_libraries(phoenix_vulkan_deps INTERFACE phoenix_volk)
target_include_directories(phoenix_vulkan_deps INTERFACE "${vma_SOURCE_DIR}/include" "${vma_hpp_SOURCE_DIR}/include")

target_compile_definitions(phoenix_vulkan_deps INTERFACE
    # Activates the Vulkan backend in the backend registry, the dispatcher
    # factory and the capability report.
    PHOENIX_BACKEND_VULKAN

    # vulkan-hpp configuration, mirroring the reference project:
    #   NO_CONSTRUCTORS / NO_STRUCT_CONSTRUCTORS -> designated initializers,
    #   NO_PROTOTYPES + DISPATCH_LOADER_DYNAMIC  -> every entry point is
    #   resolved at runtime (by volk / the default dispatcher), so the binary
    #   links against no Vulkan import library at all.
    VULKAN_HPP_NO_CONSTRUCTORS
    VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
    VK_NO_PROTOTYPES
    VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
    # ...and volk, not vulkan-hpp, is the ONE component that opens the loader
    # library. With the dynamic-loader tool disabled, vk::raii::Context takes
    # volk's vkGetInstanceProcAddr instead of dlopen'ing vulkan-1 a second time.
    VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL=0

    # VMA must use the same dynamically-resolved entry points; with
    # VK_NO_PROTOTYPES its static path would not link.
    VMA_STATIC_VULKAN_FUNCTIONS=0
    VMA_DYNAMIC_VULKAN_FUNCTIONS=1
)
if(WIN32)
    # NOMINMAX only: volk pulls in windows.h, and its min/max macros break
    # std::min/max in every TU that also sees a Vulkan header. NOT
    # WIN32_LEAN_AND_MEAN — CUDA's nvtx headers need the parts it strips, and
    # this define reaches TUs that include cuda/typedef.cuh.
    target_compile_definitions(phoenix_vulkan_deps INTERFACE NOMINMAX)
endif()

# --- device FFT: VkFFT + glslang -------------------------------------------
#
# VkFFT is the Vulkan counterpart of cuFFT (source/backend/vulkan/fft_vulkan.cpp).
# It is header-only, but its Vulkan backend (VKFFT_BACKEND=0) generates GLSL at
# runtime and compiles it with glslang, so glslang is a hard dependency here —
# there is no precompiled-SPIR-V mode for the Vulkan backend in any current
# release. (The CUDA/HIP backends use NVRTC/hipRTC instead, which is why only
# this one needs a shader compiler.)
#
# Both are pinned like every other dependency in this file. glslang is kept on
# the SAME SDK tag as Vulkan-Headers/volk so the SPIR-V it emits matches the
# headers the rest of the backend was built against.
set(VKFFT_GIT_TAG   "v1.3.4"               CACHE STRING "Pin the VkFFT release to fetch")
set(GLSLANG_GIT_TAG "vulkan-sdk-1.4.328.1" CACHE STRING "Pin the glslang release to fetch")

# VkFFT is fetched WITHOUT add_subdirectory (same SOURCE_SUBDIR trick as above):
# its CMakeLists builds the VkFFT_TestSuite benchmark executable and fetches its
# own glslang copy, none of which we want.
FetchContent_Declare(vkfft
    GIT_REPOSITORY https://github.com/DTolm/VkFFT.git
    GIT_TAG        ${VKFFT_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
    SOURCE_SUBDIR  "phoenix-headers-only"
)

# glslang IS configured (it is a real library build), with everything trimmed
# that we do not use — mirroring how cmake/dsl.cmake trims Slang. ENABLE_OPT=OFF
# in particular drops the SPIRV-Tools optimizer, which would otherwise need
# glslang's External/ submodules that GIT_SHALLOW does not bring in.
set(ENABLE_OPT                OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL               OFF CACHE BOOL "" FORCE)
set(ENABLE_SPVREMAPPER        OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES   OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_JS         OFF CACHE BOOL "" FORCE)
set(ENABLE_CTEST              OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS             OFF CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL            OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS         OFF CACHE BOOL "" FORCE)

FetchContent_Declare(glslang
    GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git
    GIT_TAG        ${GLSLANG_GIT_TAG}
    GIT_SHALLOW    TRUE
    GIT_PROGRESS   TRUE
)

FetchContent_MakeAvailable(vkfft glslang)

# vkFFT.h reaches for "glslang_c_interface.h" by bare name, which normally means
# putting glslang/Include/ on the include path. That directory also holds
# Common.h, Types.h, arrays.h and friends — generic names that would then shadow
# same-named headers in every TU of whatever target links this. A one-file shim
# that forwards to the real header keeps the include path clean; the real
# header's own relative includes still resolve next to itself.
set(_phoenix_glslang_shim "${CMAKE_BINARY_DIR}/vkfft_glslang_shim")
file(WRITE "${_phoenix_glslang_shim}/glslang_c_interface.h"
"// Generated by cmake/vulkan.cmake -- do not edit.\n"
"#pragma once\n"
"#include \"${glslang_SOURCE_DIR}/glslang/Include/glslang_c_interface.h\"\n")

target_include_directories(phoenix_vulkan_deps INTERFACE
    "${vkfft_SOURCE_DIR}/vkFFT"
    "${_phoenix_glslang_shim}"
)
# VKFFT_BACKEND=0 selects the Vulkan backend (1 = CUDA, 2 = HIP, 3 = OpenCL).
target_compile_definitions(phoenix_vulkan_deps INTERFACE VKFFT_BACKEND=0)
target_link_libraries(phoenix_vulkan_deps INTERFACE glslang)
if(TARGET SPIRV)
    # glslang splits the GLSL front end (glslang) from the SPIR-V back end
    # (SPIRV); VkFFT calls glslang_program_SPIRV_generate, which lives in the latter.
    target_link_libraries(phoenix_vulkan_deps INTERFACE SPIRV)
endif()

endif() # PHOENIX_BACKEND_VULKAN
