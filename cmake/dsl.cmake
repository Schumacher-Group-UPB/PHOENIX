# --- JIT/DSL phase: Slang toolchain + emit wiring ---
#
# Gated behind -DPHOENIX_DSL=ON (default OFF) so ordinary solver builds never
# pay the Slang build cost. Provides:
#   - `slangc` executable (FetchContent source build, heavy options trimmed)
#   - phoenix_emit_slang_cuda(<gen.cu> <slang files...>) — reusable build-time
#     emission helper: runs slangc -target cuda on the given files and writes
#     the self-contained CUDA source to <gen.cu>.
#   - phoenix_check_slang_spirv(<gen.spv> <slang files...>) — build-time SPIR-V
#     compile check for the same source (fails the build on error).
#
# Slang is pinned to a release tag and fetched with GIT_SHALLOW=FALSE so its
# get_git_version() sees tags (needed for versioning); submodules are fetched
# because slang's external/ dependencies (spirv-tools, spirv-headers, ...) are
# git submodules.

if(PHOENIX_DSL)

set(SLANG_GIT_TAG "v2026.14.1" CACHE STRING "Pin the shader-slang release to fetch")

FetchContent_Declare(slang
    GIT_REPOSITORY  https://github.com/shader-slang/slang.git
    GIT_TAG         ${SLANG_GIT_TAG}
    GIT_SHALLOW     FALSE   # slang's version detection needs the git tags
    GIT_RECURSE_SUBMODULES TRUE
    GIT_PROGRESS    TRUE
)

# Trim the Slang build to just the compiler library + slangc CLI. Everything
# else (tests, examples, LLVM, DXC/DXIL, GFX/RHI, daemons, proxy) is disabled.
set(SLANG_ENABLE_TESTS        OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_EXAMPLES     OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_SLANGD       OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_SLANGI       OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_REPLAYER     OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_GFX          OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_SLANG_RHI    OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_SLANG_GLSLANG OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_DXIL         OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_CUDA         OFF CACHE BOOL "" FORCE)
set(SLANG_ENABLE_SLANG_PROXY  OFF CACHE BOOL "" FORCE)
set(SLANG_SLANG_LLVM_FLAVOR   "DISABLE" CACHE STRING "" FORCE)

# slangc (the only Slang artifact PHOENIX consumes) links core + slang, never
# the runtime library. slang-rt recompiles all of core a second time with
# SLANG_RT_DYNAMIC_EXPORT, so dropping it avoids that redundant pass.
set(SLANG_ENABLE_SLANGRT      OFF CACHE BOOL "" FORCE)
# No WebGPU/Dawn/Tint: PHOENIX's Vulkan JIT path is SPIR-V (spirv-tools), and
# the CUDA path is NVRTC. These only skip the Dawn/Tint shared-lib downloads
# (and their WebGPU emission is still compiled in source/slang, so this is
# purely about not fetching the binaries).
set(SLANG_EXCLUDE_DAWN        ON CACHE BOOL "" FORCE)
set(SLANG_EXCLUDE_TINT        ON CACHE BOOL "" FORCE)
# Production (non-UNIT_TEST) module build; drops the development macros from
# the standard/module compilation.
set(SLANG_STANDARD_MODULE_DEVELOP_BUILD OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(slang)

# MinGW-w64's DirectX headers (d3d11shader.h:331) use the C++ keyword
# `namespace` as a parameter name and cannot be compiled as C++.
# SLANG_ENABLE_DXBC_SUPPORT otherwise defaults to 1 on SLANG_WINDOWS_FAMILY
# (include/slang.h), which pulls d3dcompiler.h into slang-fxc-compiler.cpp.
# PHOENIX never uses FXC/DXBC (Vulkan -> SPIR-V, CUDA -> NVRTC), and the gfx/
# RHI targets are already disabled, so disabling DXBC for GCC is safe. MSVC
# keeps its original 1. Idempotent: string(REPLACE) is a no-op when already
# applied. Matches the fetched-dep patch convention used in cmake/dependencies.cmake.
string(CONCAT _slang_dxbc_block
    "    #if defined(__GNUC__) && !defined(_MSC_VER)\n"
    "        #define SLANG_ENABLE_DXBC_SUPPORT 0\n"
    "    #else\n"
    "        #define SLANG_ENABLE_DXBC_SUPPORT 1\n"
    "    #endif")
file(READ "${slang_SOURCE_DIR}/include/slang.h" _slang_h)
string(REPLACE
    "    #define SLANG_ENABLE_DXBC_SUPPORT 1"
    "${_slang_dxbc_block}"
    _slang_h "${_slang_h}")
file(WRITE "${slang_SOURCE_DIR}/include/slang.h" "${_slang_h}")

# MinGW-w64 does not link the MSVC CRT `_dupenv_s` (it is declared dllimport in
# mingw's <stdlib.h> but the symbol is absent from the import library, so a bare
# reference gives `__imp__dupenv_s`). MinGW's declaration also means an inline
# shim of the same name collides in every TU that includes it, so instead use the
# portable getenv() path that Slang already has for non-MSVC builds: the only
# Windows branch that calls `_dupenv_s` is source/core/slang-platform.cpp:307,
# so relax that guard to exclude MinGW.
file(READ "${slang_SOURCE_DIR}/source/core/slang-platform.cpp" _slang_platform)
# The fetched tree uses CRLF; normalize to LF so the multi-line match is
# line-ending-agnostic. We intentionally leave the file LF-only afterward —
# compilation is end-of-line agnostic, and it keeps the patch idempotent
# (the CRLF round-trip is not reliable in CMake's string(REPLACE)).
string(REPLACE "\r\n" "\n" _slang_platform "${_slang_platform}")
string(REPLACE
    "#ifdef _WIN32\n    char* value = nullptr;\n    size_t len = 0;\n    errno_t err = _dupenv_s(&value, &len, String(name).getBuffer());"
    "#if defined(_WIN32) && !defined(__MINGW32__)\n    char* value = nullptr;\n    size_t len = 0;\n    errno_t err = _dupenv_s(&value, &len, String(name).getBuffer());"
    _slang_platform "${_slang_platform}")
file(WRITE "${slang_SOURCE_DIR}/source/core/slang-platform.cpp" "${_slang_platform}")

# On MinGW, Slang's slangc / slang-bootstrap define a `wmain` entry point
# (source/slangc/main.cpp:124) and expect the Unicode CRT. Without -municode the
# MinGW linker selects the `WinMain` startup and fails with "undefined reference
# to WinMain" — slang-bootstrap defines `slangc_main`, not `main`, so it has no
# console fallback. MSVC resolves `wmain` automatically, so this is MinGW-only.
# A link-side flag is sufficient; the .cpp compiles identically either way.
if(MINGW)
    foreach(_slang_exe IN ITEMS slang-bootstrap slangc slang-dispatcher)
        if(TARGET ${_slang_exe})
            target_link_options(${_slang_exe} PRIVATE "-municode")
        endif()
    endforeach()
endif()

if(NOT TARGET slangc)
    message(FATAL_ERROR "PHOENIX_DSL=ON but the slangc target was not produced")
endif()

# Reusable build-time emission helper (Slang -> CUDA C++).
# All listed slang files are one translation unit; the emitted .cu is
# self-contained (slang's CUDA prelude is inlined) and needs only nvcc.
# Optional trailing keyword `defines <def1> <def2> ...` (after the source
# files) passes -D<defN> to slangc — used to select code variants via
# preprocessor macros in a single .slang body. The remaining arguments before
# `defines` are the sources.
function(phoenix_emit_slang_cuda gen_cu)
    set(_slang_srcs ${ARGN})
    set(_slangc_defs "")
    list(FIND _slang_srcs "defines" _def_idx)
    if(_def_idx GREATER -1)
        # Everything after `defines` is a -D item; everything before is a source.
        math(EXPR _def_start "${_def_idx} + 1")
        list(LENGTH _slang_srcs _arg_len)
        list(SUBLIST _slang_srcs 0 ${_def_idx} _src_items)
        list(SUBLIST _slang_srcs ${_def_start} ${_arg_len} _def_items)
        set(_slang_srcs ${_src_items})
        foreach(_def IN LISTS _def_items)
            list(APPEND _slangc_defs "-D${_def}")
        endforeach()
    endif()
    add_custom_command(
        OUTPUT  ${gen_cu}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}"
        COMMAND $<TARGET_FILE:slangc>
                -target cuda
                -line-directive-mode none
                -I "${PROJECT_SOURCE_DIR}/include/dsl/prelude"
                ${_slangc_defs}
                -o "${gen_cu}"
                ${_slang_srcs}
        DEPENDS slangc ${_slang_srcs}
        COMMENT "slang -> CUDA C++: ${gen_cu}"
        VERBATIM
    )
    # Force configure to re-run when the .slang sources change.
    set_source_files_properties(${_slang_srcs} PROPERTIES
        CONFIGURE_DEPENDS ON
    )
endfunction()

# Embed the authored kernel DSL sources (kernels/dsl/*.dsl) into a generated
# header so the JIT runtime needs no runtime file dependency. Each source
# becomes a raw string literal `kDslSource_<name>`.
function(phoenix_embed_dsl_sources gen_header)
    get_filename_component(_dir "${gen_header}" DIRECTORY)
    file(MAKE_DIRECTORY "${_dir}")   # file(GENERATE) does not create the dir
    set(_content "// Generated by cmake/dsl.cmake -- do not edit.\n#pragma once\n\n")
    foreach(_f IN LISTS ARGN)
        get_filename_component(_name "${_f}" NAME_WE)
        file(READ "${_f}" _txt)
        string(REPLACE "\r" "" _txt "${_txt}")
        string(APPEND _content "constexpr const char* kDslSource_${_name} = R\"DSL(${_txt})DSL\";\n")
    endforeach()
    file(GENERATE OUTPUT "${gen_header}" CONTENT "${_content}")
endfunction()

# The embedded kernel sources live next to the solver; generated at configure
# time so the main binary (PHOENIX_DSL=ON) can include them.
phoenix_embed_dsl_sources(
    "${CMAKE_BINARY_DIR}/dsl/kernels_gen.hpp"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/gp_scalar.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/gp_scalar_linear_fourier.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/gp_scalar_nonlinear.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/gp_scalar_independent.dsl"
    # Utility families: FFT shift/mask, Philox RNG noise, block reductions, halo.
    "${PROJECT_SOURCE_DIR}/kernels/dsl/fft_mask.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/fft_shift.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/rng_gaussian.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/rng_uniform.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/noise_convolve.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/noise_scale.dsl"
    # Not physics: the STREAM-style copy the benchmark roofline measures against.
    "${PROJECT_SOURCE_DIR}/kernels/dsl/bandwidth_probe.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_real.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_sum_complex.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_abs2_complex.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_finish_real.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_finish_complex.dsl"
    # One source per family: the complex/real instantiation is chosen by the
    # caller through EmitConfig::type_aliases ($T / $P), not by a second file.
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_extrema_blocks.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_extrema_finish.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/halo_sync.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/halo_to_subgrid.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/halo_to_full.dsl"
)

# Build-time SPIR-V compile check (done-criterion: prelude compiles to SPIR-V
# without error). The .spv artifact is informational; a failed compile breaks
# the build, which is exactly the check we want.
function(phoenix_check_slang_spirv gen_spv)
    set(_slang_srcs ${ARGN})
    add_custom_command(
        OUTPUT  ${gen_spv}
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}"
        COMMAND $<TARGET_FILE:slangc>
                -target spirv
                -line-directive-mode none
                -I "${PROJECT_SOURCE_DIR}/include/dsl/prelude"
                -o "${gen_spv}"
                ${_slang_srcs}
        DEPENDS slangc ${_slang_srcs}
        COMMENT "slang -> SPIR-V: ${gen_spv}"
        VERBATIM
    )
    set_source_files_properties(${_slang_srcs} PROPERTIES
        CONFIGURE_DEPENDS ON
    )
endfunction()

endif() # PHOENIX_DSL
