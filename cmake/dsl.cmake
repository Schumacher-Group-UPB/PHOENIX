set(SLANG_GIT_TAG "v2026.14.1" CACHE STRING "Pin the shader-slang release to fetch")

FetchContent_Declare(slang
    GIT_REPOSITORY  https://github.com/shader-slang/slang.git
    GIT_TAG         ${SLANG_GIT_TAG}
    GIT_SHALLOW     FALSE
    GIT_RECURSE_SUBMODULES TRUE
    GIT_PROGRESS    TRUE
)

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

set(SLANG_ENABLE_SLANGRT      OFF CACHE BOOL "" FORCE)
set(SLANG_EXCLUDE_DAWN        ON CACHE BOOL "" FORCE)
set(SLANG_EXCLUDE_TINT        ON CACHE BOOL "" FORCE)
set(SLANG_STANDARD_MODULE_DEVELOP_BUILD OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(slang)

# MinGW-w64's d3d11shader.h:331 uses the C++ keyword `namespace` as a parameter
# name and cannot be compiled as C++. SLANG_ENABLE_DXBC_SUPPORT otherwise
# defaults to 1 on Windows, which pulls d3dcompiler.h into
# slang-fxc-compiler.cpp. PHOENIX never uses FXC/DXBC (Vulkan -> SPIR-V,
# CUDA -> NVRTC), so disable it for GCC only; MSVC keeps its original 1.
# Idempotent: string(REPLACE) is a no-op when already applied.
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

# MinGW-w64 does not link the MSVC CRT `_dupenv_s` (declared dllimport in
# mingw's <stdlib.h> but absent from the import library), and an inline shim of
# the same name collides in every TU that includes it. Relax the guard in
# slang-platform.cpp:307 to exclude MinGW so Slang's portable getenv() path is
# used instead. The fetched tree uses CRLF; normalize to LF so the multi-line
# match below is line-ending-agnostic and the patch stays idempotent.
file(READ "${slang_SOURCE_DIR}/source/core/slang-platform.cpp" _slang_platform)
string(REPLACE "\r\n" "\n" _slang_platform "${_slang_platform}")
string(REPLACE
    "#ifdef _WIN32\n    char* value = nullptr;\n    size_t len = 0;\n    errno_t err = _dupenv_s(&value, &len, String(name).getBuffer());"
    "#if defined(_WIN32) && !defined(__MINGW32__)\n    char* value = nullptr;\n    size_t len = 0;\n    errno_t err = _dupenv_s(&value, &len, String(name).getBuffer());"
    _slang_platform "${_slang_platform}")
file(WRITE "${slang_SOURCE_DIR}/source/core/slang-platform.cpp" "${_slang_platform}")

# slangc / slang-bootstrap define a `wmain` entry point; without -municode the
# MinGW linker selects the WinMain startup and fails with "undefined reference
# to WinMain". MSVC resolves `wmain` automatically, so this is MinGW-only.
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

function(phoenix_emit_slang_cuda gen_cu)
    set(_slang_srcs ${ARGN})
    set(_slangc_defs "")
    list(FIND _slang_srcs "defines" _def_idx)
    if(_def_idx GREATER -1)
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
    set_source_files_properties(${_slang_srcs} PROPERTIES
        CONFIGURE_DEPENDS ON
    )
endfunction()

function(phoenix_embed_dsl_sources gen_header)
    get_filename_component(_dir "${gen_header}" DIRECTORY)
    file(MAKE_DIRECTORY "${_dir}")
    set(_content "// Generated by cmake/dsl.cmake -- do not edit.\n#pragma once\n\n")
    foreach(_f IN LISTS ARGN)
        get_filename_component(_name "${_f}" NAME_WE)
        file(READ "${_f}" _txt)
        string(REPLACE "\r" "" _txt "${_txt}")
        string(APPEND _content "constexpr const char* kDslSource_${_name} = R\"DSL(${_txt})DSL\";\n")
    endforeach()
    file(GENERATE OUTPUT "${gen_header}" CONTENT "${_content}")
endfunction()

# The Slang prelude (`complex.slang`, `philox.slang`, `spectral.slang`) is baked
# into the binary exactly like the fixed DSL kernels, so no prelude directory has
# to ship beside the executable. `emitSkeleton` prepends these strings to every
# emitted kernel instead of `#include`-ing them, which makes the emitted source
# self-contained (and the emitted-source hash covers the prelude for the JIT
# cache).
function(phoenix_embed_dsl_prelude gen_header)
    get_filename_component(_dir "${gen_header}" DIRECTORY)
    file(MAKE_DIRECTORY "${_dir}")
    set(_content "// Generated by cmake/dsl.cmake -- do not edit.\n#pragma once\n\n")
    foreach(_f IN LISTS ARGN)
        # The sources are read at configure time, so an edit must re-run cmake.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_f}")
        get_filename_component(_name "${_f}" NAME_WE)
        file(READ "${_f}" _txt)
        string(REPLACE "\r" "" _txt "${_txt}")
        # MSVC caps one string-literal token at 16380 bytes, so the text goes in as
        # adjacent raw literals of at most 8000 characters, which the compiler concatenates.
        string(LENGTH "${_txt}" _total)
        set(_literal "")
        set(_pos 0)
        while(_pos LESS _total)
            string(SUBSTRING "${_txt}" ${_pos} 8000 _piece)
            string(APPEND _literal "R\"DSL(${_piece})DSL\"\n")
            math(EXPR _pos "${_pos} + 8000")
        endwhile()
        string(APPEND _content "constexpr const char* kDslPrelude_${_name} =\n${_literal};\n")
    endforeach()
    file(GENERATE OUTPUT "${gen_header}" CONTENT "${_content}")
endfunction()

phoenix_embed_dsl_prelude(
    "${CMAKE_BINARY_DIR}/dsl/prelude_gen.hpp"
    "${PROJECT_SOURCE_DIR}/include/dsl/prelude/complex.slang"
    "${PROJECT_SOURCE_DIR}/include/dsl/prelude/philox.slang"
    "${PROJECT_SOURCE_DIR}/include/dsl/prelude/spectral.slang"
)

phoenix_embed_dsl_sources(
    "${CMAKE_BINARY_DIR}/dsl/kernels_gen.hpp"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/fft_mask.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/fft_shift.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/rng_gaussian.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/rng_uniform.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/noise_convolve.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/noise_scale.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/bandwidth_probe.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/gather_region.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/spectral_extend.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_real.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_sum_complex.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_abs2_complex.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_blocks_abs_complex.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_finish_real.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_finish_complex.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_extrema_blocks.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_extrema_finish.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_stats_blocks.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/reduce_stats_finish.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/halo_sync.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/halo_to_subgrid.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/halo_to_full.dsl"
    "${PROJECT_SOURCE_DIR}/kernels/dsl/level_transfer.dsl"
)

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
