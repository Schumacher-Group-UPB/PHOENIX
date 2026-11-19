# Release bundle staging (cmake/package.cmake).
#
# `cmake --install <build> --prefix <dir>` produces a self-contained folder:
# the PHOENIX executable plus the Slang toolchain this build compiled against.
# The runtime (CUDA toolkit / Vulkan loader / MSVC runtime) is a documented
# prerequisite, never shipped.
#
# Layout:
#   Windows: flat (slangc.exe needs its DLLs beside it; PHOENIX looks there first).
#   Linux:   bin/ + lib/ so slangc's embedded RUNPATH resolves its libraries.
#
# The executable name carries a per-backend suffix (PHOENIX_EXE_SUFFIX, set by
# CI), so the three builds do not collide when extracted into one folder.

if(NOT TARGET ${EXE_NAME})
    return()
endif()

if(WIN32)
    set(_phx_bin_dir ".")
    set(_phx_lib_dir ".")
else()
    set(_phx_bin_dir "bin")
    set(_phx_lib_dir "lib")
endif()

# A dedicated component keeps `cmake --install --component phoenix_bundle` from
# also installing the FetchContent dependencies' own install rules.
set(_phx_component "phoenix_bundle")

install(TARGETS ${EXE_NAME} RUNTIME DESTINATION "${_phx_bin_dir}" COMPONENT ${_phx_component})

# The bundled Slang toolchain (the version this build emitted against).
install(PROGRAMS "$<TARGET_FILE:slangc>" DESTINATION "${_phx_bin_dir}" COMPONENT ${_phx_component})
if(TARGET slang)
    install(FILES "$<TARGET_FILE:slang>" DESTINATION "${_phx_lib_dir}" COMPONENT ${_phx_component})
endif()
# The GLSL module's target/output name varies across Slang versions.
if(TARGET slang-glslang)
    install(FILES "$<TARGET_FILE:slang-glslang>" DESTINATION "${_phx_lib_dir}" COMPONENT ${_phx_component})
elseif(TARGET slang-glsl-module)
    install(FILES "$<TARGET_FILE:slang-glsl-module>" DESTINATION "${_phx_lib_dir}" COMPONENT ${_phx_component})
endif()

# The SPIR-V back end (slang-glslang). This is NOT optional for a Vulkan build:
# without it `slangc -target spirv` fails with
#   error[E00100]: failed to load downstream compiler 'spirv-opt'
# Slang's own target only exists when SLANG_ENABLE_SLANG_GLSLANG is ON, which
# cmake/dsl.cmake pins OFF (Slang's vendored glslang defines the same CMake
# targets as the glslang cmake/vulkan.cmake fetches for VkFFT). Hosts that take
# the module from the matching official Slang release point this variable at it;
# it lands beside the other Slang libraries with its release filename intact,
# because slangc resolves the module by its versioned name on Linux.
set(PHOENIX_SLANG_GLSLANG_MODULE "" CACHE FILEPATH
    "Path to the slang-glslang module (SPIR-V back end) to ship in the bundle. \
Leave empty when the source build produced the slang-glslang target.")
if(PHOENIX_SLANG_GLSLANG_MODULE)
    # Absolute or repo-relative; CI passes a repo-relative path because a native
    # CMake on Windows cannot read the /d/a/... form Git Bash produces.
    get_filename_component(_phx_slang_module "${PHOENIX_SLANG_GLSLANG_MODULE}" ABSOLUTE
                           BASE_DIR "${PROJECT_SOURCE_DIR}")
    if(NOT EXISTS "${_phx_slang_module}")
        message(FATAL_ERROR
            "PHOENIX_SLANG_GLSLANG_MODULE is set to '${PHOENIX_SLANG_GLSLANG_MODULE}' "
            "(resolved to '${_phx_slang_module}'), which does not exist.")
    endif()
    if(TARGET slang-glslang)
        message(WARNING
            "PHOENIX_SLANG_GLSLANG_MODULE is set, but this build produced its own "
            "slang-glslang target. Both will be installed; remove the variable if the "
            "target already exists.")
    endif()
    install(FILES "${_phx_slang_module}" DESTINATION "${_phx_lib_dir}" COMPONENT ${_phx_component})
endif()

install(FILES "${PROJECT_SOURCE_DIR}/cmake/packaging/REQUIREMENTS.txt" DESTINATION "." COMPONENT ${_phx_component})
