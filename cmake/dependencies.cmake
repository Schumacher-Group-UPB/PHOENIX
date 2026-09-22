FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.12.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

include(cmake/fftw.cmake)

FetchContent_Declare(miniz
    GIT_REPOSITORY https://github.com/richgel999/miniz.git
    GIT_TAG        2.1.0
    GIT_SHALLOW    TRUE
)
FetchContent_GetProperties(miniz)
if(NOT miniz_POPULATED)
    FetchContent_Populate(miniz)
endif()

include(cmake/dsl.cmake)

if(SFML)
    set(SFML_BUILD_EXAMPLES   OFF CACHE BOOL "" FORCE)
    set(SFML_BUILD_DOC        OFF CACHE BOOL "" FORCE)
    set(SFML_BUILD_TEST_SUITE OFF CACHE BOOL "" FORCE)
    set(SFML_USE_STATIC_STD_LIBS OFF CACHE BOOL "" FORCE)

    if(SFML_STATIC)
        set(BUILD_SHARED_LIBS      OFF CACHE BOOL "" FORCE)
        set(SFML_STATIC_LIBRARIES  ON  CACHE BOOL "" FORCE)
    else()
        set(BUILD_SHARED_LIBS      ON  CACHE BOOL "" FORCE)
        set(SFML_STATIC_LIBRARIES  OFF CACHE BOOL "" FORCE)
    endif()

    FetchContent_Declare(SFML
        GIT_REPOSITORY https://github.com/SFML/SFML.git
        GIT_TAG        3.1.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(SFML)

    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.9-docking
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui)

    file(READ "${imgui_SOURCE_DIR}/imconfig.h" _imconfig)
    string(REPLACE "//#define ImDrawIdx unsigned int"
                   "#define ImDrawIdx unsigned int"
                   _imconfig "${_imconfig}")
    file(WRITE "${imgui_SOURCE_DIR}/imconfig.h" "${_imconfig}")

    set(IMGUI_DIR          ${imgui_SOURCE_DIR} CACHE PATH "" FORCE)
    set(IMGUI_SFML_FIND_SFML OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(imgui-sfml
        GIT_REPOSITORY https://github.com/SFML/imgui-sfml.git
        GIT_TAG        v3.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui-sfml)

    FetchContent_Declare(implot3d
        GIT_REPOSITORY https://github.com/brenocq/implot3d.git
        GIT_TAG        v0.4
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(implot3d)
    include_directories("${implot3d_SOURCE_DIR}")

    FetchContent_Declare(implot
        GIT_REPOSITORY https://github.com/epezent/implot.git
        GIT_TAG        v1.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(implot)
    include_directories("${implot_SOURCE_DIR}")

    FetchContent_Declare(nativefiledialog-extended
        GIT_REPOSITORY https://github.com/btzy/nativefiledialog-extended.git
        GIT_TAG        v1.3.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nativefiledialog-extended)

    FetchContent_Declare(ImNodeFlow
        GIT_REPOSITORY https://github.com/Fattorino/ImNodeFlow.git
        GIT_TAG        e4cb0989c302e0ae324ff03ed1b3f0d2851ee630
    )
    FetchContent_MakeAvailable(ImNodeFlow)
    include_directories("${imnodeflow_SOURCE_DIR}/include")

    FetchContent_Declare(imspinner
        GIT_REPOSITORY https://github.com/dalerank/imspinner.git
        GIT_TAG        ffe57a9cf741a92bdb6042cd4f8eb152b9c95b1d
    )
    FetchContent_MakeAvailable(imspinner)
    include_directories("${imspinner_SOURCE_DIR}")
endif()
