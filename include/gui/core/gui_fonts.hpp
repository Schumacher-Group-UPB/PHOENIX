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
#include "resources/fa_solid_900_ttf.hpp" // embedded FontAwesome solid subset

namespace PHOENIX::Gui {

/** @brief Returns the first existing path from the candidate list, or an empty string. */
inline std::string findExistingFont( const char* const* candidates, size_t n ) {
    for ( size_t i = 0; i < n; i++ ) {
        if ( std::filesystem::exists( candidates[i] ) )
            return candidates[i];
    }
    return {};
}

/**
 * @brief Loads a system TTF font with the extra glyph ranges the UI uses (✓, ✗, γ,
 * ≥, ¹, ², µ, …). The ImGui built-in default font covers only basic Latin,
 * so special characters would render as '?'. A symbol font is MERGED on top so
 * glyphs missing from the primary font (e.g. ✓/✗) are filled in. Falls back to
 * the default font (no-op) when no suitable system font is found.
 *
 * Must be called AFTER ImGui::SFML::Init() and BEFORE the first frame.
 */
inline void loadUiFont() {
    static const char* candidates[] = {
        "C:/Windows/Fonts/segoeui.ttf", // Segoe UI (Windows 10+)
        "C:/Windows/Fonts/arial.ttf",   // Arial
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", // Linux
        "/usr/share/fonts/TTF/DejaVuSans.ttf",             // Linux (older)
        "/System/Library/Fonts/Helvetica.ttc",             // macOS
    };
    const std::string path = findExistingFont( candidates, std::size( candidates ) );

    if ( path.empty() ) {
        PHOENIX::print::warn( "No system font found - falling back to the ImGui default font (special characters may render as '?')" );
        return;
    }

    ImGuiIO& io    = ImGui::GetIO();
    const float sz = 18.0f; // matches ImGui default font size

    // Glyph ranges: default Latin + Latin-1 supplement + Greek + misc symbols.
    // ImGui's GetGlyphRangesDefault() covers Latin; the extra ranges add the
    // special characters the UI relies on.
    static const ImWchar ranges[] = {
        0x0020, 0x00FF, // Basic Latin + Latin-1 Supplement (¹ ² µ …)
        0x03B0, 0x03FF, // Greek (γ …)
        0x2000, 0x2BFF, // Punctuation, superscripts (⁻), arrows, dingbats (✓ ✗)
        0xFB00, 0xFB06, // Latin ligatures
        0,
    };

    ImFont* font = io.Fonts->AddFontFromFileTTF( path.c_str(), sz, nullptr, ranges );
    if ( !font ) {
        PHOENIX::print::warn( "Failed to load UI font: " + path + " - keeping the ImGui default font" );
        return;
    }

    // Merge the embedded FontAwesome solid subset FIRST, so it owns the whole
    // Private-Use-Area range (U+E000..U+F8FF) that the icon macros in
    // gui/core/icons.hpp live in. It must precede the symbol font below: that
    // font also maps parts of the PUA, and MergeMode only fills codepoints still
    // missing, so merging it first would shadow the icons.
    {
        ImFontConfig cfg;
        cfg.MergeMode            = true;
        cfg.FontDataOwnedByAtlas = false; // the byte vector is a static global
        static const ImWchar icon_ranges[] = {
            0xE000, 0xF8FF, // Private Use Area: every FontAwesome glyph
            0,
        };
        if ( io.Fonts->AddFontFromMemoryTTF(
                 PHOENIX::Misc::Resources::fa_solid_900_ttf.data(),
                 (int)PHOENIX::Misc::Resources::fa_solid_900_ttf.size(), sz, &cfg, icon_ranges ) ) {
            PHOENIX::print::info( "Merged FontAwesome icon font (solid subset)" );
        } else {
            PHOENIX::print::warn( "Failed to merge FontAwesome icon font" );
        }
    }

    // Merge a symbol font for glyphs the primary font lacks (e.g. ✓ U+2713,
    // ✗ U+2717 in Segoe UI). MergeMode adds only codepoints missing from the
    // primary font, so the primary font's look is preserved everywhere else.
    static const char* symbol_candidates[] = {
        "C:/Windows/Fonts/seguisym.ttf",  // Segoe UI Symbol (Windows 10+)
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", // DejaVu covers ✓ ✗
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/AppleSymbols.ttf", // macOS
    };
    const std::string sym_path = findExistingFont( symbol_candidates, std::size( symbol_candidates ) );

    if ( !sym_path.empty() ) {
        ImFontConfig cfg;
        cfg.MergeMode = true;
        // Merge the full symbol-font glyph coverage (the entire Basic
        // Multilingual Plane). MergeMode only adds codepoints MISSING from the
        // primary font, so the primary font's look is preserved everywhere it
        // already has a glyph. Supplementary-plane ranges (> U+FFFF) are not
        // usable here: ImGui's ImWchar glyph ranges are 16-bit unsigned.
        static const ImWchar sym_ranges[] = {
            0x0020, 0xD7FF, // BMP below the PUA
            0xF900, 0xFFFF, // BMP above the PUA (the PUA itself belongs to the icon font)
            0,
        };
        if ( io.Fonts->AddFontFromFileTTF( sym_path.c_str(), sz, &cfg, sym_ranges ) ) {
            PHOENIX::print::info( "Merged symbol font (full glyph coverage): " + sym_path );
        } else {
            PHOENIX::print::warn( "Failed to merge symbol font: " + sym_path );
        }
    }

    // AddFontFromFileTTF appends to Fonts[] but does NOT change FontDefault;
    // the default font (Fonts[0]) is what ImGui uses unless we point FontDefault
    // at the newly added font.
    io.FontDefault = font;

    PHOENIX::print::info( "Loaded UI font: " + path );

    // imgui-sfml must re-upload the font atlas after adding a font.
    (void)ImGui::SFML::UpdateFontTexture();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
