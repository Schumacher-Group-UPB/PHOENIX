#pragma once

#ifdef SFML_RENDER

/**
 * @file phoenix_theme.hpp
 * @brief PHOENIX GUI theme: the default custom dark style and its light variant.
 *
 * The dark palette and the metrics are the design tokens of the GUI restructure mockup
 * (bg #0d1017, editor #10131b, panel #141822, field #1d2130, accent #7a6ff0, text #e4e7ee,
 * muted #8b92a5); the light palette is derived from the same roles.
 *
 * A compile-time switch (CMake option `THEME`) selects this style or the vendored
 * Adobe Spectrum one: -DTHEME=PHOENIX (default) or -DTHEME=spectrum. At run time the
 * appearance chooses the scale (Preferences or `--ui-scale`) and the dark or light colours (`--theme`).
 */

#include "imgui.h"

#if defined(PHOENIX_THEME_SPECTRUM)
#include "gui/core/imgui_spectrum.h"
#endif

namespace PHOENIX::Gui {

/**
 * @brief Colour theme of the GUI.
 */
enum class ThemeMode {
    Dark,  ///< The default dark theme.
    Light, ///< Light variant with the same accent.
};

/**
 * @brief Process-wide GUI appearance: the UI scale in effect and the colour theme chosen at launch (`--theme`).
 * Every ImGui surface, including popouts and the capture surface, reads it when it builds its fonts and style
 * (ImGuiSurface::refreshAppearance()), so all windows agree.
 */
struct GuiAppearance {
    float     scale = 1.0f;            ///< UI scale factor in effect; zero or negative is treated as 1. Changed only by GuiApp, between frames.
    ThemeMode mode  = ThemeMode::Dark; ///< Colour theme.
};

/**
 * @brief The appearance every surface applies in its own create() and refreshAppearance().
 * @return [GuiAppearance&] The single mutable instance; GuiApp sets it before the first surface is created and
 * changes the scale only between frames.
 */
inline GuiAppearance& guiAppearance() {
    static GuiAppearance appearance;
    return appearance;
}

/**
 * @brief Applies the compile-time-selected GUI theme and the appearance to the current context.
 * Resets the whole ImGuiStyle to the unscaled base first and scales every style size once
 * (ImGuiStyle::ScaleAllSizes), so reapplying at another scale never compounds. The fonts are not
 * scaled here: loadUiFont() rasterises them at the scaled size, so ImGuiIO::FontGlobalScale stays 1.
 * The light mode replaces the colour table only.
 * @note Must be called with the surface current and outside a frame. The style is stored per ImGui
 * context, so every surface applies it itself (ImGuiSurface::refreshAppearance()). The Spectrum theme
 * ignores both scale and mode for the style; its fonts still follow the scale.
 */
inline void applyGuiTheme() {
#if defined(PHOENIX_THEME_SPECTRUM)
    ImGui::Spectrum::StyleColorsSpectrum( true );
#else
    const GuiAppearance& look    = guiAppearance();
    const float          uiScale = look.scale > 0.0f ? look.scale : 1.0f;
    const bool           light   = look.mode == ThemeMode::Light;
    const ImVec4 Accent = light ? ImVec4( 0.33f, 0.30f, 0.80f, 1.0f ) : ImVec4( 0.478f, 0.435f, 0.941f, 1.0f );
    const ImVec4 Green  = light ? ImVec4( 0.12f, 0.58f, 0.42f, 1.0f ) : ImVec4( 0.298f, 0.765f, 0.541f, 1.0f );

    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::GetIO().FontGlobalScale = 1.0f;
    ImGui::GetStyle() = ImGuiStyle();
    if ( light ) ImGui::StyleColorsLight();
    else         ImGui::StyleColorsDark();

    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowPadding      = ImVec2( 16, 12 );
    s.FramePadding       = ImVec2( 12, 8 );
    s.CellPadding        = ImVec2( 10, 8 );
    s.ItemSpacing        = ImVec2( 10, 8 );
    s.ItemInnerSpacing   = ImVec2( 8, 6 );
    s.WindowRounding     = 10;
    s.ChildRounding      = 10;
    s.FrameRounding      = 8;
    s.PopupRounding      = 10;
    s.ScrollbarRounding  = 4;
    s.GrabRounding       = 8;
    s.TabRounding        = 8;
    s.WindowBorderSize   = 1;
    s.ChildBorderSize    = 1;
    s.FrameBorderSize    = 0;
    s.PopupBorderSize    = 1;
    s.ScrollbarSize      = 10;
    s.DockingSeparatorSize = 8;
    s.GrabMinSize        = 12;

    ImVec4* c = s.Colors;
    if ( light ) {
        c[ImGuiCol_Text]                  = ImVec4( .10f, .12f, .18f, 1 );
        c[ImGuiCol_TextDisabled]          = ImVec4( .40f, .44f, .54f, 1 );
        c[ImGuiCol_WindowBg]              = ImVec4( .972f, .976f, .988f, 1 );
        c[ImGuiCol_ChildBg]               = ImVec4( .995f, .995f, 1.f, 1 );
        c[ImGuiCol_PopupBg]               = ImVec4( .995f, .995f, 1.f, 1 );
        c[ImGuiCol_Border]                = ImVec4( .10f, .12f, .25f, .12f );
        c[ImGuiCol_FrameBg]               = ImVec4( .90f, .91f, .95f, 1 );
        c[ImGuiCol_FrameBgHovered]        = ImVec4( .85f, .87f, .93f, 1 );
        c[ImGuiCol_FrameBgActive]         = ImVec4( .80f, .82f, .91f, 1 );
        c[ImGuiCol_TitleBg]               = c[ImGuiCol_TitleBgActive] = c[ImGuiCol_WindowBg];
        c[ImGuiCol_MenuBarBg]             = ImVec4( .925f, .932f, .958f, 1 );
        c[ImGuiCol_Button]                = ImVec4( .84f, .86f, .93f, 1 );
        c[ImGuiCol_ButtonHovered]         = ImVec4( .76f, .79f, .91f, 1 );
        c[ImGuiCol_ButtonActive]          = ImVec4( .66f, .64f, .91f, 1 );
        c[ImGuiCol_Header]                = ImVec4( Accent.x, Accent.y, Accent.z, .14f );
        c[ImGuiCol_HeaderHovered]         = ImVec4( Accent.x, Accent.y, Accent.z, .24f );
        c[ImGuiCol_HeaderActive]          = ImVec4( Accent.x, Accent.y, Accent.z, .36f );
        c[ImGuiCol_CheckMark]             = c[ImGuiCol_SliderGrab] = Accent;
        c[ImGuiCol_SliderGrabActive]      = ImVec4( .25f, .22f, .72f, 1 );
        c[ImGuiCol_ScrollbarBg]           = ImVec4( 0, 0, 0, 0 );
        c[ImGuiCol_ScrollbarGrab]         = ImVec4( .62f, .65f, .74f, .8f );
        c[ImGuiCol_ScrollbarGrabHovered]  = ImVec4( .52f, .55f, .66f, .9f );
        c[ImGuiCol_ScrollbarGrabActive]   = ImVec4( .42f, .45f, .58f, 1 );
        c[ImGuiCol_TableHeaderBg]         = ImVec4( .90f, .91f, .95f, 1 );
        c[ImGuiCol_TableRowBgAlt]         = ImVec4( 0, 0, 0, .035f );
        c[ImGuiCol_ModalWindowDimBg]      = ImVec4( .2f, .22f, .3f, .45f );
    } else {
        c[ImGuiCol_Text]                  = ImVec4( .894f, .906f, .933f, 1 );
        c[ImGuiCol_TextDisabled]          = ImVec4( .545f, .573f, .647f, 1 );
        c[ImGuiCol_WindowBg]              = ImVec4( .063f, .075f, .106f, 1 );
        c[ImGuiCol_ChildBg]               = ImVec4( .078f, .094f, .133f, 1 );
        c[ImGuiCol_PopupBg]               = ImVec4( .090f, .106f, .153f, 1 );
        c[ImGuiCol_Border]                = ImVec4( 1, 1, 1, .08f );
        c[ImGuiCol_FrameBg]               = ImVec4( .114f, .129f, .188f, 1 );
        c[ImGuiCol_FrameBgHovered]        = ImVec4( .149f, .169f, .247f, 1 );
        c[ImGuiCol_FrameBgActive]         = ImVec4( .18f, .20f, .29f, 1 );
        c[ImGuiCol_TitleBg]               = c[ImGuiCol_TitleBgActive] = c[ImGuiCol_WindowBg];
        c[ImGuiCol_MenuBarBg]             = ImVec4( .051f, .063f, .090f, 1 );
        c[ImGuiCol_Button]                = ImVec4( .169f, .188f, .275f, 1 );
        c[ImGuiCol_ButtonHovered]         = ImVec4( .212f, .235f, .345f, 1 );
        c[ImGuiCol_ButtonActive]          = ImVec4( .30f, .28f, .55f, 1 );
        c[ImGuiCol_Header]                = ImVec4( Accent.x, Accent.y, Accent.z, .16f );
        c[ImGuiCol_HeaderHovered]         = ImVec4( Accent.x, Accent.y, Accent.z, .26f );
        c[ImGuiCol_HeaderActive]          = ImVec4( Accent.x, Accent.y, Accent.z, .40f );
        c[ImGuiCol_CheckMark]             = c[ImGuiCol_SliderGrab] = Accent;
        c[ImGuiCol_SliderGrabActive]      = ImVec4( .549f, .510f, .961f, 1 );
        c[ImGuiCol_TableHeaderBg]         = ImVec4( .114f, .129f, .188f, 1 );
        c[ImGuiCol_TableRowBgAlt]         = ImVec4( 1, 1, 1, .025f );
        c[ImGuiCol_ModalWindowDimBg]      = ImVec4( .015f, .02f, .04f, .72f );
    }
    c[ImGuiCol_Tab]                   = c[ImGuiCol_ChildBg];
    c[ImGuiCol_TabHovered]            = c[ImGuiCol_HeaderHovered];
    c[ImGuiCol_TabSelected]           = c[ImGuiCol_Header];
    c[ImGuiCol_TabDimmed]             = c[ImGuiCol_ChildBg];
    c[ImGuiCol_TabDimmedSelected]     = c[ImGuiCol_Header];
    c[ImGuiCol_DockingEmptyBg]        = c[ImGuiCol_MenuBarBg];
    c[ImGuiCol_TabSelectedOverline]   = Accent;
    c[ImGuiCol_Separator]             = c[ImGuiCol_Border];
    c[ImGuiCol_SeparatorHovered]      = c[ImGuiCol_SeparatorActive] = Accent;
    c[ImGuiCol_ResizeGrip]            = ImVec4( Accent.x, Accent.y, Accent.z, .18f );
    c[ImGuiCol_ResizeGripHovered]     = c[ImGuiCol_ResizeGripActive] = Accent;
    c[ImGuiCol_PlotLines]             = Accent;
    c[ImGuiCol_PlotHistogram]         = Green;
    c[ImGuiCol_TextSelectedBg]        = ImVec4( Accent.x, Accent.y, Accent.z, .35f );
    c[ImGuiCol_NavCursor]             = Accent;
    s.ScaleAllSizes( uiScale );
#endif
}

}

#endif
