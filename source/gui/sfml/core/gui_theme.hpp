#pragma once

// DEPRECATED — A1 replaced with ImGui::Spectrum::StyleColorsSpectrum().
// Kept as reference; remove once Spectrum is fully validated.
#ifdef SFML_RENDER

#include "imgui.h"

namespace PHOENIX::Gui {

inline void applyPhoenixTheme() {
    ImGuiStyle& style = ImGui::GetStyle();
    ImVec4*     c     = style.Colors;
    const ImVec4 accent{ 0.537f, 0.706f, 0.980f, 1.0f }; // #89B4FA sky-blue

    c[ImGuiCol_WindowBg]             = { 0.118f, 0.118f, 0.180f, 1.0f }; // #1E1E2E
    c[ImGuiCol_ChildBg]              = { 0.098f, 0.098f, 0.157f, 1.0f };
    c[ImGuiCol_PopupBg]              = { 0.118f, 0.118f, 0.180f, 1.0f };
    c[ImGuiCol_Text]                 = { 0.804f, 0.839f, 0.957f, 1.0f }; // #CDD6F4
    c[ImGuiCol_TextDisabled]         = { 0.459f, 0.471f, 0.573f, 1.0f };
    c[ImGuiCol_FrameBg]              = { 0.157f, 0.157f, 0.235f, 1.0f };
    c[ImGuiCol_FrameBgHovered]       = { 0.220f, 0.220f, 0.314f, 1.0f };
    c[ImGuiCol_FrameBgActive]        = { 0.271f, 0.271f, 0.380f, 1.0f };
    c[ImGuiCol_TitleBg]              = { 0.098f, 0.098f, 0.157f, 1.0f };
    c[ImGuiCol_TitleBgActive]        = { 0.157f, 0.157f, 0.243f, 1.0f };
    c[ImGuiCol_MenuBarBg]            = { 0.098f, 0.098f, 0.157f, 1.0f };
    c[ImGuiCol_Header]               = { accent.x, accent.y, accent.z, 0.31f };
    c[ImGuiCol_HeaderHovered]        = { accent.x, accent.y, accent.z, 0.50f };
    c[ImGuiCol_HeaderActive]         = { accent.x, accent.y, accent.z, 0.70f };
    c[ImGuiCol_Button]               = { accent.x, accent.y, accent.z, 0.25f };
    c[ImGuiCol_ButtonHovered]        = { accent.x, accent.y, accent.z, 0.45f };
    c[ImGuiCol_ButtonActive]         = { accent.x, accent.y, accent.z, 0.65f };
    c[ImGuiCol_CheckMark]            = accent;
    c[ImGuiCol_SliderGrab]           = { accent.x, accent.y, accent.z, 0.75f };
    c[ImGuiCol_SliderGrabActive]     = accent;
    c[ImGuiCol_Separator]            = { 0.220f, 0.220f, 0.314f, 1.0f };
    c[ImGuiCol_SeparatorHovered]     = { accent.x, accent.y, accent.z, 0.50f };
    c[ImGuiCol_SeparatorActive]      = { accent.x, accent.y, accent.z, 0.80f };
    c[ImGuiCol_Tab]                  = { 0.118f, 0.118f, 0.180f, 1.0f };
    c[ImGuiCol_TabHovered]           = { accent.x, accent.y, accent.z, 0.50f };
    c[ImGuiCol_TabActive]            = { 0.314f, 0.459f, 0.671f, 1.0f };
    c[ImGuiCol_TabUnfocused]         = { 0.098f, 0.098f, 0.157f, 1.0f };
    c[ImGuiCol_TabUnfocusedActive]   = { 0.220f, 0.290f, 0.420f, 1.0f };
    c[ImGuiCol_ScrollbarBg]          = { 0.098f, 0.098f, 0.157f, 1.0f };
    c[ImGuiCol_ScrollbarGrab]        = { 0.314f, 0.314f, 0.459f, 1.0f };
    c[ImGuiCol_ScrollbarGrabHovered] = { 0.400f, 0.400f, 0.560f, 1.0f };
    c[ImGuiCol_ScrollbarGrabActive]  = accent;
    c[ImGuiCol_PlotLines]            = { accent.x, accent.y, accent.z, 0.90f };
    c[ImGuiCol_PlotHistogram]        = { accent.x, accent.y, accent.z, 0.90f };
    c[ImGuiCol_DockingPreview]       = { accent.x, accent.y, accent.z, 0.50f };
    c[ImGuiCol_ResizeGrip]           = { accent.x, accent.y, accent.z, 0.25f };
    c[ImGuiCol_ResizeGripHovered]    = { accent.x, accent.y, accent.z, 0.50f };
    c[ImGuiCol_ResizeGripActive]     = { accent.x, accent.y, accent.z, 0.80f };

    style.WindowRounding = 4.0f;
    style.FrameRounding  = 3.0f;
    style.GrabRounding   = 3.0f;
    style.TabRounding    = 4.0f;
    style.FramePadding   = { 6.0f, 4.0f };
    style.ItemSpacing    = { 8.0f, 5.0f };
    style.WindowPadding  = { 8.0f, 8.0f };
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
