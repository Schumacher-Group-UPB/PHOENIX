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
    FetchContent_GetProperties(imgui)
    if(NOT imgui_POPULATED)
        FetchContent_Populate(imgui)
    endif()

    # Architecture Override: Enable 32-bit indices for high-density plotting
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
    FetchContent_GetProperties(implot3d)
    if(NOT implot3d_POPULATED)
        FetchContent_Populate(implot3d)
    endif()
    include_directories("${implot3d_SOURCE_DIR}")

    # Visualization Layer: ImPlot v1.0
    FetchContent_Declare(implot
        GIT_REPOSITORY https://github.com/epezent/implot.git
        GIT_TAG        v1.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_GetProperties(implot)
    if(NOT implot_POPULATED)
        FetchContent_Populate(implot)
    endif()
    include_directories("${implot_SOURCE_DIR}")

    # --- A1: Additional GUI dependencies ---

    # Serialisation backbone (must precede VisualNodeSystem — first-declare wins)
    FetchContent_Declare(nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG        v3.12.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)

    # Native OS file dialogs
    FetchContent_Declare(nativefiledialog-extended
        GIT_REPOSITORY https://github.com/btzy/nativefiledialog-extended.git
        GIT_TAG        v1.3.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(nativefiledialog-extended)

    # Timeline node-graph widget
    FetchContent_Declare(VisualNodeSystem
        GIT_REPOSITORY https://github.com/Azzinoth/VisualNodeSystem.git
        GIT_TAG        v0.2.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(VisualNodeSystem)
    include_directories("${VisualNodeSystem_SOURCE_DIR}")
    target_include_directories(VisualNodeSystem PRIVATE "${imgui_SOURCE_DIR}")

    # Patch: VisualNodeSystem v0.2.0 uses ImGui 1.92 PushFont(ptr, size) — shim to 1.91 PushFont(ptr)
    file(READ "${VisualNodeSystem_SOURCE_DIR}/SubSystems/VisualNodeArea/VisualNodeAreaRendering.cpp" _vnar)
    string(REPLACE "ImGui::PushFont(nullptr, GetNodeTitleHeight(Node) * 0.9f);"
                   "ImGui::PushFont(nullptr);"
                   _vnar "${_vnar}")
    string(REPLACE "ImGui::PushFont(NODE_CORE.Fonts[0], 16.0f * Zoom);"
                   "ImGui::PushFont(NODE_CORE.Fonts[0]);"
                   _vnar "${_vnar}")
    file(WRITE "${VisualNodeSystem_SOURCE_DIR}/SubSystems/VisualNodeArea/VisualNodeAreaRendering.cpp" "${_vnar}")
endif()
