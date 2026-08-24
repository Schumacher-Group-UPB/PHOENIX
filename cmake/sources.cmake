# Mixed-compiler source sets:
#   CUDA_SOURCES — every *.cu under source/, compiled by nvcc.
#   HOST_SOURCES — every *.cpp under source/, compiled by the host compiler.
# The old CPU/GPU wrapper generation (cpu_*.cpp / gpu_*.cu) is gone.
file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/*.cu")
file(GLOB_RECURSE HOST_SOURCES  CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/*.cpp")

# Exclude gui from the auto-glob and re-add it explicitly below (the gui tree is
# globbed like the rest of source/ so new modules are picked up automatically via
# CONFIGURE_DEPENDS). source/gui/*.cu covers both the generic source/gui/<category>/
# modules and the SFML-specific source/gui/sfml/ backend.
list(FILTER CUDA_SOURCES EXCLUDE REGEX ".*/source/gui/.*")
list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/gui/.*")
# source/dsl/ is owned by the phoenix_dsl_parser static library (built only with
# -DPHOENIX_DSL=ON, see cmake/dsl_parser.cmake); it is never part of the main
# solver binary.
list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/dsl/.*")
# source/backend/vulkan/ is host-compiler territory (.cpp only, so the glob
# already routes it to HOST_SOURCES and never to nvcc) and it only compiles
# against the fetched Vulkan headers, so it drops out of a build configured
# without the backend.
if(NOT PHOENIX_BACKEND_VULKAN)
    list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/backend/vulkan/.*")
endif()
file(GLOB_RECURSE GUI_CU CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/gui/*.cu")
list(APPEND CUDA_SOURCES ${GUI_CU})

# implot3d, implot, and imnodeflow sources added after the glob so they are not
# wiped by GLOB_RECURSE
if(SFML)
    list(APPEND HOST_SOURCES
        "${implot3d_SOURCE_DIR}/implot3d.cpp"
        "${implot3d_SOURCE_DIR}/implot3d_items.cpp"
        "${implot3d_SOURCE_DIR}/implot3d_meshes.cpp"
        "${implot_SOURCE_DIR}/implot.cpp"
        "${implot_SOURCE_DIR}/implot_items.cpp"
        "${imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp"
        "${PROJECT_SOURCE_DIR}/source/gui/core/imgui_spectrum.cpp"
        "${imnodeflow_SOURCE_DIR}/src/ImNodeFlow.cpp"
    )
endif()

include_directories("${PROJECT_SOURCE_DIR}/include")
include_directories("${PROJECT_SOURCE_DIR}/")
