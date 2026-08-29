# Mixed-compiler source sets:
#   HOST_SOURCES — every *.cpp under source/, compiled by the host compiler
#                  (solver, system, GUI, backend-neutral backend code, ...).
#   CUDA_SOURCES — every *.cu under source/backend/cuda/, compiled by nvcc.
#                  That tree is the ONLY nvcc-compiled code in the project; a
#                  Vulkan-only build configures without enable_language(CUDA).
file(GLOB_RECURSE HOST_SOURCES  CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/*.cpp")

# source/dsl/ is owned by the phoenix_dsl_parser static library (built only with
# -DPHOENIX_DSL=ON, see cmake/dsl_parser.cmake); it is never part of the main
# solver binary.
list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/dsl/.*")
# source/backend/vulkan/ and source/backend/cuda/ are backend implementations;
# each drops out of a build configured without its backend. The CUDA tree is
# host-compiled .cpp too (device_cuda/fft_cuda/jit_compiler/...), so it must be
# excluded wholesale, not just its .cu files.
if(NOT PHOENIX_BACKEND_VULKAN)
    list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/backend/vulkan/.*")
endif()
if(PHOENIX_BACKEND_CUDA)
    file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/backend/cuda/*.cu")
else()
    list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/backend/cuda/.*")
endif()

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
