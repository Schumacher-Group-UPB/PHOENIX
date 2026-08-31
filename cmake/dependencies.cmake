# --- Core dependency (serialisation backbone, needed for timeline I/O) ---

# Serialisation (must precede VisualNodeSystem — first-declare wins)
FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.12.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# FFTW for every build (CPU + GPU): PHOENIX::fftw (double) + PHOENIX::fftwf (single).
# System package preferred; official 3.3.11 tarball built otherwise (see cmake/fftw.cmake).
include(cmake/fftw.cmake)

# ZIP container for the .phoenix project format (A2). miniz is a public-domain
# ZIP reader/writer. It is POPULATED but not added as a subdirectory: its source
# files are compiled directly into the solver (see cmake/sources.cmake) so the
# build does not pull in miniz's example executables, and a headless (non-SFML)
# build gets it too — the .phoenix format is a core solver feature, not a GUI
# one. 2.1.0 is the last self-contained layout (no generated export header, the
# ZIP API lives in miniz_zip.h and the library sources are the four .c files).
# The ZIP API (mz_zip_reader_*/mz_zip_writer_*) is included via miniz_zip.h.
FetchContent_Declare(miniz
    GIT_REPOSITORY https://github.com/richgel999/miniz.git
    GIT_TAG        2.1.0
    GIT_SHALLOW    TRUE
)
FetchContent_GetProperties(miniz)
if(NOT miniz_POPULATED)
    FetchContent_Populate(miniz)
endif()

# JIT/DSL phase: Slang toolchain + emit wiring, gated behind -DPHOENIX_DSL
# (default OFF). See cmake/dsl.cmake.
include(cmake/dsl.cmake)

if(SFML)
    # Optimize SFML Build by disabling peripheral components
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

    # Core Foundation: SFML 3.1.0
    FetchContent_Declare(SFML
        GIT_REPOSITORY https://github.com/SFML/SFML.git
        GIT_TAG        3.1.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(SFML)

    # Core UI: Dear ImGui
    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.9-docking
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui)

    # Architecture Override: Enable 32-bit indices for high-density plotting
    # Note: This must be done after FetchContent_MakeAvailable
    file(READ "${imgui_SOURCE_DIR}/imconfig.h" _imconfig)
    string(REPLACE "//#define ImDrawIdx unsigned int"
                   "#define ImDrawIdx unsigned int"
                   _imconfig "${_imconfig}")
    file(WRITE "${imgui_SOURCE_DIR}/imconfig.h" "${_imconfig}")

    # Binding Layer: ImGui-SFML 3.0
    set(IMGUI_DIR          ${imgui_SOURCE_DIR} CACHE PATH "" FORCE)
    set(IMGUI_SFML_FIND_SFML OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(imgui-sfml
        GIT_REPOSITORY https://github.com/SFML/imgui-sfml.git
        GIT_TAG        v3.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui-sfml)

    # Visualization Layer: ImPlot3D v0.4
    FetchContent_Declare(implot3d
        GIT_REPOSITORY https://github.com/brenocq/implot3d.git
        GIT_TAG        v0.4
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(implot3d)
    include_directories("${implot3d_SOURCE_DIR}")

    # Visualization Layer: ImPlot v1.0
    FetchContent_Declare(implot
        GIT_REPOSITORY https://github.com/epezent/implot.git
        GIT_TAG        v1.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(implot)
    include_directories("${implot_SOURCE_DIR}")

    # --- Additional GUI dependencies ---

    # Native OS file dialogs
    FetchContent_Declare(nativefiledialog-extended
        GIT_REPOSITORY https://github.com/btzy/nativefiledialog-extended.git
        GIT_TAG        v1.3.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nativefiledialog-extended)

    # Timeline node-graph widget (C++17, minimal deps, RelWithDebInfo-friendly)
    FetchContent_Declare(ImNodeFlow
        GIT_REPOSITORY https://github.com/Fattorino/ImNodeFlow.git
        GIT_TAG        e4cb0989c302e0ae324ff03ed1b3f0d2851ee630
    )
    FetchContent_MakeAvailable(ImNodeFlow)
    include_directories("${imnodeflow_SOURCE_DIR}/include")

    # Header-only loading spinners (used to indicate active history-matrix output).
    # Pinned commit ffe57a9 — do not bump without re-verifying the API.
    FetchContent_Declare(imspinner
        GIT_REPOSITORY https://github.com/dalerank/imspinner.git
        GIT_TAG        ffe57a9cf741a92bdb6042cd4f8eb152b9c95b1d
    )
    FetchContent_MakeAvailable(imspinner)
    include_directories("${imspinner_SOURCE_DIR}")
endif()