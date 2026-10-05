#pragma once

#ifdef SFML_RENDER

/**
 * @file phoenix_theme.hpp
 * @brief PHOENIX GUI theme (the default custom dark style).
 *
 * The style body was adapted from the custom "SHOWCASE_STYLE == 2" design of
 * modern_imgui.cpp; the showcase widgets and the alternative styles were
 * dropped. A compile-time switch (CMake option `THEME`) keeps the vendored
 * Adobe Spectrum theme available:
 *
 *   -DTHEME=PHOENIX   (default) -> PHOENIX_THEME_PHOENIX
 *   -DTHEME=spectrum            -> PHOENIX_THEME_SPECTRUM
 *
 * Must be called AFTER ImGui::SFML::Init() (or per-surface create) and before
 * the first frame. The style is stored per ImGui context, so every surface
 * applies it in its own create().
 */

#include "imgui.h"

#if defined(PHOENIX_THEME_SPECTRUM)
#include "gui/core/imgui_spectrum.h"
#endif

namespace PHOENIX::Gui {

/** @brief Apply the compile-time-selected PHOENIX GUI theme to the current context. */
inline void applyGuiTheme( float scale = 1.0f ) {
#if defined(PHOENIX_THEME_SPECTRUM)
    (void)scale;
    ImGui::Spectrum::StyleColorsSpectrum( true );
#else
    const float  uiScale = scale > 0.0f ? scale : 1.0f;
    const ImVec4 Accent( 0.47f, 0.44f, 0.95f, 1.0f );
    const ImVec4 Green( 0.34f, 0.82f, 0.65f, 1.0f );

    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::GetStyle() = ImGuiStyle(); // Reset before scaling; safe to reapply.
    ImGui::StyleColorsDark();

    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowPadding      = ImVec2( 24, 24 );
    s.FramePadding       = ImVec2( 12, 8 );
    s.CellPadding        = ImVec2( 12, 10 );
    s.ItemSpacing        = ImVec2( 12, 12 );
    s.ItemInnerSpacing   = ImVec2( 8, 6 );
    s.WindowRounding     = 12;
    s.ChildRounding      = 10;
    s.FrameRounding      = 6;
    s.PopupRounding      = 8;
    s.ScrollbarRounding  = 9;
    s.GrabRounding       = 6;
    s.TabRounding        = 6;
    s.WindowBorderSize   = 1;
    s.ChildBorderSize    = 1;
    s.FrameBorderSize    = 0;
    s.PopupBorderSize    = 1;
    s.ScrollbarSize      = 12;
    s.GrabMinSize        = 12;

    ImVec4* c = s.Colors;
    c[ImGuiCol_Text]                  = ImVec4( .91f, .93f, .97f, 1 );
    c[ImGuiCol_TextDisabled]          = ImVec4( .49f, .54f, .63f, 1 );
    c[ImGuiCol_WindowBg]              = ImVec4( .055f, .065f, .09f, 1 );
    c[ImGuiCol_ChildBg]               = ImVec4( .08f, .095f, .125f, 1 );
    c[ImGuiCol_PopupBg]               = ImVec4( .10f, .12f, .16f, 1 );
    c[ImGuiCol_Border]                = ImVec4( .22f, .26f, .33f, .65f );
    c[ImGuiCol_FrameBg]               = ImVec4( .12f, .14f, .19f, 1 );
    c[ImGuiCol_FrameBgHovered]        = ImVec4( .17f, .19f, .26f, 1 );
    c[ImGuiCol_FrameBgActive]         = ImVec4( .21f, .23f, .32f, 1 );
    c[ImGuiCol_TitleBg]               = c[ImGuiCol_TitleBgActive] = c[ImGuiCol_WindowBg];
    c[ImGuiCol_MenuBarBg]             = c[ImGuiCol_ChildBg];
    c[ImGuiCol_Button]                = ImVec4( .17f, .19f, .27f, 1 );
    c[ImGuiCol_ButtonHovered]         = ImVec4( .25f, .27f, .39f, 1 );
    c[ImGuiCol_ButtonActive]          = ImVec4( .32f, .30f, .55f, 1 );
    c[ImGuiCol_Header]                = ImVec4( .27f, .25f, .48f, .65f );
    c[ImGuiCol_HeaderHovered]         = ImVec4( .37f, .34f, .65f, .75f );
    c[ImGuiCol_HeaderActive]          = ImVec4( .42f, .38f, .76f, 1 );
    c[ImGuiCol_CheckMark]             = c[ImGuiCol_SliderGrab] = Accent;
    c[ImGuiCol_SliderGrabActive]      = ImVec4( .65f, .61f, 1, 1 );
    c[ImGuiCol_Tab]                   = c[ImGuiCol_FrameBg];
    c[ImGuiCol_TabHovered]            = c[ImGuiCol_HeaderHovered];
    c[ImGuiCol_TabSelected]           = c[ImGuiCol_Header];
    c[ImGuiCol_TabSelectedOverline]   = Accent;
    c[ImGuiCol_Separator]             = c[ImGuiCol_Border];
    c[ImGuiCol_SeparatorHovered]      = c[ImGuiCol_SeparatorActive] = Accent;
    c[ImGuiCol_ResizeGrip]            = ImVec4( .47f, .44f, .95f, .18f );
    c[ImGuiCol_ResizeGripHovered]     = c[ImGuiCol_ResizeGripActive] = Accent;
    c[ImGuiCol_PlotLines]             = Accent;
    c[ImGuiCol_PlotHistogram]         = Green;
    c[ImGuiCol_TableHeaderBg]         = ImVec4( .12f, .14f, .20f, 1 );
    c[ImGuiCol_TableRowBgAlt]         = ImVec4( 1, 1, 1, .025f );
    c[ImGuiCol_TextSelectedBg]        = ImVec4( .47f, .44f, .95f, .35f );
    c[ImGuiCol_NavCursor]             = Accent;
    c[ImGuiCol_ModalWindowDimBg]      = ImVec4( .015f, .02f, .04f, .72f );
    s.ScaleAllSizes( uiScale );
#endif
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
