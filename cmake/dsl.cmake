# --- B234 JIT/DSL phase (subplan 11+): Slang toolchain + emit wiring ---
#
# Gated behind -DPHOENIX_DSL=ON (default OFF) so ordinary solver builds never
# pay the Slang build cost. Provides:
#   - `slangc` executable (FetchContent source build, heavy options trimmed)
#   - phoenix_emit_slang_cuda(<gen.cu> <slang files...>) — reusable build-time
#     emission helper: runs slangc -target cuda on the given files and writes
#     the self-contained CUDA source to <gen.cu> (subplan 12 reuses this).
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

FetchContent_MakeAvailable(slang)

if(NOT TARGET slangc)
    message(FATAL_ERROR "PHOENIX_DSL=ON but the slangc target was not produced")
endif()

# Reusable build-time emission helper (D-44 CUDA path: Slang -> CUDA C++).
# All listed slang files are one translation unit; the emitted .cu is
# self-contained (slang's CUDA prelude is inlined) and needs only nvcc.
# Optional trailing keyword `defines <def1> <def2> ...` (after the source
# files) passes -D<defN> to slangc — used by the subplan-12 spike to select
# the baked / vector-loads / aot-style variants via preprocessor macros in a
# single .slang body. The remaining arguments before `defines` are the sources.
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
