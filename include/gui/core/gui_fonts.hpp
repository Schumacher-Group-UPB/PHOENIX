#pragma once

#ifdef SFML_RENDER

#include <iostream>
#include <string>
#include "imgui.h"
#include "imgui-SFML.h"
#include "misc/commandline_io.hpp"

namespace PHOENIX::Gui {

// Returns the first existing path from the candidate list, or an empty string.
inline std::string findExistingFont( const char* const* candidates, size_t n ) {
    for ( size_t i = 0; i < n; i++ ) {
        const char* c = candidates[i];
        FILE*       f = nullptr;
#ifdef _MSC_VER
        if ( fopen_s( &f, c, "rb" ) == 0 ) {
#else
        f = fopen( c, "rb" );
        if ( f ) {
#endif
            fclose( f );
            return c;
        }
    }
    return {};
}

// Loads a system TTF font with the extra glyph ranges the UI uses (✓, ✗, γ,
// ≥, ¹, ², µ, …). The ImGui built-in default font covers only basic Latin,
// so special characters would render as '?'. A symbol font is MERGED on top so
// glyphs missing from the primary font (e.g. ✓/✗) are filled in. Falls back to
// the default font (no-op) when no suitable system font is found.
//
// Must be called AFTER ImGui::SFML::Init() and BEFORE the first frame.
inline void loadUiFont() {
    static const char* candidates[] = {
        "C:/Windows/Fonts/segoeui.ttf", // Segoe UI (Windows 10+)
        "C:/Windows/Fonts/arial.ttf",   // Arial
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", // Linux
        "/usr/share/fonts/TTF/DejaVuSans.ttf",             // Linux (older)
        "/System/Library/Fonts/Helvetica.ttc",             // macOS
    };
    const std::string path = findExistingFont( candidates, sizeof( candidates ) / sizeof( candidates[0] ) );

    if ( path.empty() ) {
        std::cout << PHOENIX::CLIO::prettyPrint(
            "No system font found - falling back to the ImGui default font (special characters may render as '?')",
            PHOENIX::CLIO::Control::Warning ) << std::endl;
        return; // no system font -> keep ImGui default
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
        std::cout << PHOENIX::CLIO::prettyPrint(
            "Failed to load UI font: " + path + " - keeping the ImGui default font",
            PHOENIX::CLIO::Control::Warning ) << std::endl;
        return;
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
    const std::string sym_path = findExistingFont( symbol_candidates, sizeof( symbol_candidates ) / sizeof( symbol_candidates[0] ) );

    if ( !sym_path.empty() ) {
        ImFontConfig cfg;
        cfg.MergeMode = true;
        // Merge the full symbol-font glyph coverage (entire Basic Multilingual
        // Plane + common emoji/symbol supplementary planes). MergeMode only adds
        // codepoints MISSING from the primary font, so the primary font's look is
        // preserved everywhere it already has a glyph.
        static const ImWchar sym_ranges[] = {
            0x0020, 0xFFFF, // full BMP: ✓ ✗ γ ≥ ¹ ² µ arrows math …
            0x1F000, 0x1FAFF, // supplemental symbols & pictographs (emoji)
            0,
        };
        if ( io.Fonts->AddFontFromFileTTF( sym_path.c_str(), sz, &cfg, sym_ranges ) ) {
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Merged symbol font (full glyph coverage): " + sym_path, PHOENIX::CLIO::Control::Info ) << std::endl;
        } else {
            std::cout << PHOENIX::CLIO::prettyPrint(
                "Failed to merge symbol font: " + sym_path, PHOENIX::CLIO::Control::Warning ) << std::endl;
        }
    }

    // AddFontFromFileTTF appends to Fonts[] but does NOT change FontDefault;
    // the default font (Fonts[0]) is what ImGui uses unless we point FontDefault
    // at the newly added font.
    io.FontDefault = font;

    std::cout << PHOENIX::CLIO::prettyPrint(
        "Loaded UI font: " + path, PHOENIX::CLIO::Control::Info ) << std::endl;

    // imgui-sfml must re-upload the font atlas after adding a font.
    ImGui::SFML::UpdateFontTexture();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
