macro(add_prettycmd_definitions tgt)
    if(PRETTYCMD STREQUAL "none")
        target_compile_definitions(${tgt} PRIVATE PC3_NO_ANSI_COLORS PC3_NO_EXTENDED_SYMBOLS)
    elseif(PRETTYCMD STREQUAL "colors")
        target_compile_definitions(${tgt} PRIVATE PC3_NO_EXTENDED_SYMBOLS)
    elseif(PRETTYCMD STREQUAL "symbols")
        target_compile_definitions(${tgt} PRIVATE PC3_NO_ANSI_COLORS)
    endif()
endmacro()

macro(add_precision_definitions tgt)
    if(PRECISION STREQUAL "fp32")
        target_compile_definitions(${tgt} PRIVATE USE_32_BIT_PRECISION)
    endif()
endmacro()

macro(add_numa tgt)
    if(NUMA AND NOT NUMA STREQUAL "false")
        target_compile_definitions(${tgt} PRIVATE USE_NUMA PULSE_NUMA_DOMAINS=${NUMA})
        target_link_libraries(${tgt} PRIVATE numa)
    endif()
endmacro()

macro(enable_sfml tgt)
    if(SFML)
        # Link SFML (fetched via FetchContent) and imgui-sfml
        target_link_libraries(${tgt} PRIVATE
            sfml-graphics sfml-window sfml-system
            ImGui-SFML::ImGui-SFML
            nlohmann_json::nlohmann_json
            nfd)
        target_compile_definitions(${tgt} PRIVATE
            SFML_RENDER
            IMGUI_DEFINE_MATH_OPERATORS)

        if(SFML_STATIC)
            target_compile_definitions(${tgt} PRIVATE SFML_STATIC)
            # SFML built from source (FetchContent) bundles its own Freetype.
            # Only link the platform system libs required for a static SFML build.
            if(WIN32)
                target_link_libraries(${tgt} PRIVATE opengl32 winmm gdi32)
            endif()
        else()
            # Copy DLLs to output directory on Windows
            add_custom_command(TARGET ${tgt} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:sfml-graphics>
                    $<TARGET_FILE:sfml-window>
                    $<TARGET_FILE:sfml-system>
                    $<TARGET_FILE:ImGui-SFML::ImGui-SFML>
                    $<TARGET_FILE_DIR:${tgt}>
            )
        endif()
    endif()
endmacro()
