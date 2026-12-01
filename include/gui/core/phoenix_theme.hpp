#pragma once

#ifdef SFML_RENDER

/**
 * @file phoenix_theme.hpp
 * @brief PHOENIX GUI theme: the default custom dark style and its light variant.
 *
 * A compile-time switch (CMake option `THEME`) selects this style or the vendored
 * Adobe Spectrum one: -DTHEME=PHOENIX (default) or -DTHEME=spectrum. At run time the
 * launch appearance (`--ui-scale`, `--theme`) chooses the scale and the dark or light colours.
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
 * @brief Process-wide GUI appearance chosen at launch (`--ui-scale`, `--theme`).
 * Every ImGui surface, including popouts, reads it when it applies the theme, so all windows agree.
 */
struct GuiAppearance {
    float     scale = 1.0f;            ///< UI scale factor; zero or negative is treated as 1.
    ThemeMode mode  = ThemeMode::Dark; ///< Colour theme.
};

/**
 * @brief The appearance every surface applies in its own create().
 * @return [GuiAppearance&] The single mutable instance; set it once before the first surface is created.
 */
inline GuiAppearance& guiAppearance() {
    static GuiAppearance appearance;
    return appearance;
}

/**
 * @brief Applies the compile-time-selected GUI theme and the launch appearance to the current context.
 * Resets the whole ImGuiStyle first, so reapplying is safe. The UI scale multiplies the font
 * (ImGuiIO::FontGlobalScale) and every style size; the light mode replaces the colour table only.
 * @note Must be called after ImGui::SFML::Init() or surface creation and before
 * the first frame. The style is stored per ImGui context, so every surface applies
 * it in its own create(). The Spectrum theme ignores both scale and mode.
 */
inline void applyGuiTheme() {
#if defined(PHOENIX_THEME_SPECTRUM)
    ImGui::Spectrum::StyleColorsSpectrum( true );
#else
    const GuiAppearance& look    = guiAppearance();
    const float          uiScale = look.scale > 0.0f ? look.scale : 1.0f;
    const bool           light   = look.mode == ThemeMode::Light;
    const ImVec4 Accent = light ? ImVec4( 0.33f, 0.30f, 0.80f, 1.0f ) : ImVec4( 0.47f, 0.44f, 0.95f, 1.0f );
    const ImVec4 Green  = light ? ImVec4( 0.12f, 0.58f, 0.42f, 1.0f ) : ImVec4( 0.34f, 0.82f, 0.65f, 1.0f );

    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::GetIO().FontGlobalScale = uiScale;
    ImGui::GetStyle() = ImGuiStyle();
    if ( light ) ImGui::StyleColorsLight();
    else         ImGui::StyleColorsDark();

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
    if ( light ) {
        c[ImGuiCol_Text]                  = ImVec4( .10f, .12f, .18f, 1 );
        c[ImGuiCol_TextDisabled]          = ImVec4( .42f, .46f, .55f, 1 );
        c[ImGuiCol_WindowBg]              = ImVec4( .955f, .96f, .975f, 1 );
        c[ImGuiCol_ChildBg]               = ImVec4( .91f, .92f, .95f, 1 );
        c[ImGuiCol_PopupBg]               = ImVec4( .985f, .985f, 1.f, 1 );
        c[ImGuiCol_Border]                = ImVec4( .68f, .71f, .79f, .75f );
        c[ImGuiCol_FrameBg]               = ImVec4( .87f, .88f, .93f, 1 );
        c[ImGuiCol_FrameBgHovered]        = ImVec4( .81f, .83f, .91f, 1 );
        c[ImGuiCol_FrameBgActive]         = ImVec4( .76f, .78f, .89f, 1 );
        c[ImGuiCol_TitleBg]               = c[ImGuiCol_TitleBgActive] = c[ImGuiCol_WindowBg];
        c[ImGuiCol_MenuBarBg]             = c[ImGuiCol_ChildBg];
        c[ImGuiCol_Button]                = ImVec4( .83f, .85f, .92f, 1 );
        c[ImGuiCol_ButtonHovered]         = ImVec4( .75f, .78f, .90f, 1 );
        c[ImGuiCol_ButtonActive]          = ImVec4( .66f, .64f, .91f, 1 );
        c[ImGuiCol_Header]                = ImVec4( .60f, .58f, .91f, .45f );
        c[ImGuiCol_HeaderHovered]         = ImVec4( .53f, .50f, .89f, .55f );
        c[ImGuiCol_HeaderActive]          = ImVec4( .47f, .43f, .86f, .80f );
        c[ImGuiCol_CheckMark]             = c[ImGuiCol_SliderGrab] = Accent;
        c[ImGuiCol_SliderGrabActive]      = ImVec4( .25f, .22f, .72f, 1 );
        c[ImGuiCol_ScrollbarBg]           = ImVec4( 0, 0, 0, 0 );
        c[ImGuiCol_ScrollbarGrab]         = ImVec4( .62f, .65f, .74f, .8f );
        c[ImGuiCol_ScrollbarGrabHovered]  = ImVec4( .52f, .55f, .66f, .9f );
        c[ImGuiCol_ScrollbarGrabActive]   = ImVec4( .42f, .45f, .58f, 1 );
        c[ImGuiCol_TableHeaderBg]         = ImVec4( .84f, .86f, .92f, 1 );
        c[ImGuiCol_TableRowBgAlt]         = ImVec4( 0, 0, 0, .035f );
        c[ImGuiCol_ModalWindowDimBg]      = ImVec4( .2f, .22f, .3f, .45f );
    } else {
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
        c[ImGuiCol_TableHeaderBg]         = ImVec4( .12f, .14f, .20f, 1 );
        c[ImGuiCol_TableRowBgAlt]         = ImVec4( 1, 1, 1, .025f );
        c[ImGuiCol_ModalWindowDimBg]      = ImVec4( .015f, .02f, .04f, .72f );
    }
    c[ImGuiCol_Tab]                   = c[ImGuiCol_FrameBg];
    c[ImGuiCol_TabHovered]            = c[ImGuiCol_HeaderHovered];
    c[ImGuiCol_TabSelected]           = c[ImGuiCol_Header];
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
