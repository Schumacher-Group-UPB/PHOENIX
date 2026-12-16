file(GLOB_RECURSE HOST_SOURCES  CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/*.cpp")

list(APPEND HOST_SOURCES
    "${miniz_SOURCE_DIR}/miniz.c"
    "${miniz_SOURCE_DIR}/miniz_zip.c"
    "${miniz_SOURCE_DIR}/miniz_tinfl.c"
    "${miniz_SOURCE_DIR}/miniz_tdef.c"
)

include( "${PROJECT_SOURCE_DIR}/cmake/embed_resource.cmake" )
if( SFML )
    phoenix_embed_resource( "${PROJECT_SOURCE_DIR}/resources/logo.png"
                            "resources/logo_png.hpp" "logo_png" )
    phoenix_embed_resource( "${PROJECT_SOURCE_DIR}/resources/banner_new.png"
                            "resources/banner_png.hpp" "banner_png" )
    # FontAwesome 6 solid icon font (see include/gui/core/icons.hpp) merged into
    # the UI font for the toolbar/button icon glyphs. Downloaded at configure
    # time and embedded, so the repository ships no TTF.
    include( "${PROJECT_SOURCE_DIR}/cmake/fontawesome.cmake" )
    phoenix_embed_resource( "${PHOENIX_FA_SOLID_TTF}"
                            "resources/fa_solid_900_ttf.hpp" "fa_solid_900_ttf" )
endif()

list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/dsl/.*")
if(NOT PHOENIX_BACKEND_VULKAN)
    list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/backend/vulkan/.*")
endif()
if(PHOENIX_BACKEND_CUDA)
    file(GLOB_RECURSE CUDA_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/source/backend/cuda/*.cu")
else()
    list(FILTER HOST_SOURCES EXCLUDE REGEX ".*/source/backend/cuda/.*")
endif()

if(SFML)
    include_directories("${CMAKE_BINARY_DIR}/generated")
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
include_directories("${miniz_SOURCE_DIR}")
