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

install(FILES "${PROJECT_SOURCE_DIR}/cmake/packaging/REQUIREMENTS.md" DESTINATION "." COMPONENT ${_phx_component})
