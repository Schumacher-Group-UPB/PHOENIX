#pragma once

#ifdef SFML_RENDER

/**
 * @file gui_fonts.hpp
 * @brief System-font loading with the extra glyph coverage the UI uses.
 */

#include <filesystem>
#include <iostream>
#include <string>
#include "imgui.h"
#include "imgui-SFML.h"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "resources/fa_solid_900_ttf.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Returns the first existing path from the candidate list, or an empty string.
 * @param[in] candidates [const char* const*] Array of font file paths to probe, in preference order.
 * @param[in] n [size_t] Number of entries in @p candidates.
 * @return [std::string] First existing path, or an empty string when none exists.
 */
inline std::string findExistingFont( const char* const* candidates, size_t n ) {
    for ( size_t i = 0; i < n; i++ ) {
        if ( std::filesystem::exists( candidates[i] ) )
            return candidates[i];
    }
    return {};
}

/**
 * @brief Loads a system TTF font with the extra glyph coverage the UI uses.
 *
 * The ImGui built-in font covers basic Latin only, so ✓, ✗, γ, ≥, ¹, ² and µ
 * would render as '?'. A symbol font is merged on top to fill the glyphs the
 * primary font lacks; with no suitable system font the call is a no-op.
 * The embedded FontAwesome font is merged before the symbol font: both map parts
 * of the Private-Use-Area, and MergeMode only fills codepoints still missing, so
 * the later merge would otherwise shadow the icon glyphs. The symbol merge covers
 * the whole BMP outside the PUA because ImWchar ranges are 16-bit, which puts the
 * supplementary planes out of reach. The primary font loads at 18 px, the ImGui
 * default size. AddFontFromFileTTF appends to Fonts[] without changing
 * FontDefault, so the new font is assigned explicitly and imgui-sfml re-uploads
 * the atlas afterwards.
 * @note Must be called after ImGui::SFML::Init() and before the first frame.
 */
inline void loadUiFont() {
    static const char* candidates[] = {
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    };
    const std::string path = findExistingFont( candidates, std::size( candidates ) );

    if ( path.empty() ) {
        PHOENIX::print::warn( "No system font found - falling back to the ImGui default font (special characters may render as '?')" );
        return;
    }

    ImGuiIO& io    = ImGui::GetIO();
    const float sz = 18.0f;

    static const ImWchar ranges[] = {
        0x0020, 0x00FF, ///< Basic Latin + Latin-1 Supplement (¹ ² µ …)
        0x03B0, 0x03FF, ///< Greek (γ …)
        0x2000, 0x2BFF, ///< punctuation, superscripts (⁻), arrows, dingbats (✓ ✗)
        0xFB00, 0xFB06, ///< Latin ligatures
        0,
    };

    ImFont* font = io.Fonts->AddFontFromFileTTF( path.c_str(), sz, nullptr, ranges );
    if ( !font ) {
        PHOENIX::print::warn( "Failed to load UI font: " + path + " - keeping the ImGui default font" );
        return;
    }

    {
        ImFontConfig cfg;
        cfg.MergeMode            = true;
        cfg.FontDataOwnedByAtlas = false; ///< the byte vector is a static global
        static const ImWchar icon_ranges[] = {
            0xE000, 0xF8FF, ///< Private Use Area: every FontAwesome glyph
            0,
        };
        if ( io.Fonts->AddFontFromMemoryTTF(
                 PHOENIX::Misc::Resources::fa_solid_900_ttf.data(),
                 (int)PHOENIX::Misc::Resources::fa_solid_900_ttf.size(), sz, &cfg, icon_ranges ) ) {
            PHOENIX::print::info( "Merged FontAwesome icon font (solid)" );
        } else {
            PHOENIX::print::warn( "Failed to merge FontAwesome icon font" );
        }
    }

    static const char* symbol_candidates[] = {
        "C:/Windows/Fonts/seguisym.ttf", ///< Segoe UI Symbol (Windows 10+)
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", ///< DejaVu covers ✓ ✗
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/AppleSymbols.ttf", ///< macOS
    };
    const std::string sym_path = findExistingFont( symbol_candidates, std::size( symbol_candidates ) );

    if ( !sym_path.empty() ) {
        ImFontConfig cfg;
        cfg.MergeMode = true;
        static const ImWchar sym_ranges[] = {
            0x0020, 0xD7FF, ///< BMP below the PUA
            0xF900, 0xFFFF, ///< BMP above the PUA (the PUA itself belongs to the icon font)
            0,
        };
        if ( io.Fonts->AddFontFromFileTTF( sym_path.c_str(), sz, &cfg, sym_ranges ) ) {
            PHOENIX::print::info( "Merged symbol font (full glyph coverage): " + sym_path );
        } else {
            PHOENIX::print::warn( "Failed to merge symbol font: " + sym_path );
        }
    }

    io.FontDefault = font;

    PHOENIX::print::info( "Loaded UI font: " + path );

    (void)ImGui::SFML::UpdateFontTexture();
}

}

#endif
