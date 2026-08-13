file(GLOB_RECURSE CPP_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/*.cpp")
file(GLOB_RECURSE CU_SOURCES  CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/*.cu")

# Exclude gui backends from auto-glob; re-add the single active backend.
# The gui tree is globbed like the rest of source/ so new modules are picked
# up automatically (CONFIGURE_DEPENDS re-runs CMake when files change).
# source/gui/*.cu covers both the generic source/gui/<category>/ modules and
# the SFML-specific source/gui/sfml/ backend.
list(FILTER CU_SOURCES  EXCLUDE REGEX ".*/source/gui/.*")
list(FILTER CPP_SOURCES EXCLUDE REGEX ".*/source/gui/.*")
file(GLOB_RECURSE GUI_CU CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/gui/*.cu")
list(APPEND CU_SOURCES ${GUI_CU})

# implot3d, implot, and imnodeflow sources added after the glob so they are not
# wiped by GLOB_RECURSE
if(SFML)
    list(APPEND CPP_SOURCES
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

# ---- wrapper files (for *.cu in CPU build and *.cpp in GPU build) --
# NOTE: wrapper names are derived from the file base name only (NAME_WE),
# so every .cu source must have a globally unique base name across source/.
if(BUILD_ARCH STREQUAL "cpu")
    set(CPU_WRAPPERS)
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/cpu_wrappers")

    foreach(cu ${CU_SOURCES})
        get_filename_component(base ${cu} NAME_WE)

        # path relative to the top-level source dir:
        file(RELATIVE_PATH rel "${PROJECT_SOURCE_DIR}" "${cu}")
        string(REPLACE "\\" "/" rel "${rel}")            # use / everywhere

        set(wrapper "${CMAKE_BINARY_DIR}/cpu_wrappers/cpu_${base}.cpp")
        file(GENERATE OUTPUT "${wrapper}"
             CONTENT "#include \"${rel}\"\n")

        list(APPEND CPU_WRAPPERS "${wrapper}")
    endforeach()
endif()

if(BUILD_ARCH STREQUAL "gpu")
    set(GPU_WRAPPERS)
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/gpu_wrappers")

    foreach(cpp ${CPP_SOURCES})
        get_filename_component(base ${cpp} NAME_WE)

        file(RELATIVE_PATH rel "${PROJECT_SOURCE_DIR}" "${cpp}")
        string(REPLACE "\\" "/" rel "${rel}")

        set(wrapper "${CMAKE_BINARY_DIR}/gpu_wrappers/gpu_${base}.cu")
        file(GENERATE OUTPUT "${wrapper}"
             CONTENT "#include \"${rel}\"\n")

        list(APPEND GPU_WRAPPERS "${wrapper}")
    endforeach()
endif()
