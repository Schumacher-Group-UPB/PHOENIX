macro(add_prettycmd_definitions tgt)
    if(PRETTYCMD STREQUAL "none")
        target_compile_definitions(${tgt} PRIVATE PC3_NO_ANSI_COLORS PC3_NO_EXTENDED_SYMBOLS)
    elseif(PRETTYCMD STREQUAL "colors")
        target_compile_definitions(${tgt} PRIVATE PC3_NO_EXTENDED_SYMBOLS)
    elseif(PRETTYCMD STREQUAL "symbols")
        target_compile_definitions(${tgt} PRIVATE PC3_NO_ANSI_COLORS)
    endif()
endmacro()

macro(enable_sfml tgt)
    if(SFML)
        target_link_libraries(${tgt} PRIVATE
            sfml-graphics sfml-window sfml-system
            ImGui-SFML::ImGui-SFML
            nlohmann_json::nlohmann_json
            nfd)
        target_compile_definitions(${tgt} PRIVATE
            SFML_RENDER
            IMGUI_DEFINE_MATH_OPERATORS)

        if(THEME STREQUAL "spectrum")
            target_compile_definitions(${tgt} PRIVATE PHOENIX_THEME_SPECTRUM)
        else()
            target_compile_definitions(${tgt} PRIVATE PHOENIX_THEME_PHOENIX)
        endif()

        if(SFML_STATIC)
            target_compile_definitions(${tgt} PRIVATE SFML_STATIC)
            if(WIN32)
                target_link_libraries(${tgt} PRIVATE opengl32 winmm gdi32)
            endif()
        else()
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
