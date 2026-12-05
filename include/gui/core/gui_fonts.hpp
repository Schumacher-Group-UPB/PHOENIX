#pragma once

#ifdef SFML_RENDER

/**
 * @file gui_fonts.hpp
 * @brief System-font loading with the extra glyph coverage the UI uses, and the typeface roles of the GUI.
 */

#include <filesystem>
#include <iostream>
#include <map>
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
 * @brief The typefaces of the GUI, in design pixels at UI scale 1.
 */
enum class UiFont {
    Regular, ///< 18 px body text (the default font).
    Bold,    ///< 18 px semi-bold: section titles, editor type chip, brand.
    Title,   ///< 22 px semi-bold: the Properties tab title.
    Small,   ///< 15 px: status bar, hints, callouts, tooltip bodies.
    Tiny,    ///< 13 px: small-caps sub-section titles and tags.
};

/**
 * @brief The faces loaded into one ImGui font atlas.
 */
struct UiFontSet {
    ImFont* face[5] = { nullptr, nullptr, nullptr, nullptr, nullptr }; ///< Indexed by UiFont.
};

/**
 * @brief The font sets of all live ImGui contexts, keyed by their atlas, so every surface (main window and pop-outs) finds its own faces.
 * @return [std::map<const ImFontAtlas*, UiFontSet>&] The registry.
 */
inline std::map<const ImFontAtlas*, UiFontSet>& uiFontRegistry() {
    static std::map<const ImFontAtlas*, UiFontSet> registry;
    return registry;
}

/**
 * @brief The font face of the current ImGui context for a typeface role.
 * @param[in] role [UiFont] Wanted typeface.
 * @return [ImFont*] The face, or the default font when it was not loaded (no system font available).
 */
inline ImFont* uiFont( UiFont role ) {
    const auto it = uiFontRegistry().find( ImGui::GetIO().Fonts );
    ImFont*    f  = it == uiFontRegistry().end() ? nullptr : it->second.face[(int)role];
    return f ? f : ImGui::GetIO().FontDefault;
}

/**
 * @brief RAII scope that makes a typeface role current for the widgets drawn inside it.
 */
struct ScopedUiFont {
    /**
     * @brief Pushes the face of @p role.
     * @param[in] role [UiFont] Typeface to use until the scope ends.
     */
    explicit ScopedUiFont( UiFont role ) { ImGui::PushFont( uiFont( role ) ); }
    /**
     * @brief Pops the face.
     */
    ~ScopedUiFont() { ImGui::PopFont(); }
    /**
     * @brief Not copyable: owns one PushFont/PopFont pair.
     */
    ScopedUiFont( const ScopedUiFont& )            = delete;
    /**
     * @brief Not copyable: owns one PushFont/PopFont pair.
     */
    ScopedUiFont& operator=( const ScopedUiFont& ) = delete;
};

/**
 * @brief Loads the UI typefaces from system fonts with the extra glyph coverage the UI uses.
 *
 * The ImGui built-in font covers basic Latin only, so ✓, ✗, γ, ≥, ¹, ² and µ
 * would render as '?'. A symbol font is merged on top of every face to fill the glyphs the
 * primary font lacks; with no suitable system font the call is a no-op.
 * The embedded FontAwesome font is merged before the symbol font into every face
 * (each can carry inline icons): both map parts of the Private-Use-Area, and
 * MergeMode only fills codepoints still missing, so the later merge would otherwise shadow the
 * icon glyphs. The symbol merge covers the whole BMP outside the PUA because ImWchar ranges are
 * 16-bit, which puts the supplementary planes out of reach. The faces are Segoe UI regular at
 * 18 / 15 / 13 px and Segoe UI semibold at 18 / 22 px (bold, or the regular face, when the
 * semibold file is missing); see UiFont. AddFontFromFileTTF appends to Fonts[] without changing
 * FontDefault, so the regular face is assigned explicitly and imgui-sfml re-uploads the atlas
 * afterwards.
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
    static const char* bold_candidates[] = {
        "C:/Windows/Fonts/seguisb.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    };
    static const char* symbol_candidates[] = {
        "C:/Windows/Fonts/seguisym.ttf", ///< Segoe UI Symbol (Windows 10+)
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", ///< DejaVu covers ✓ ✗
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/System/Library/Fonts/AppleSymbols.ttf", ///< macOS
    };
    const std::string path = findExistingFont( candidates, std::size( candidates ) );

    if ( path.empty() ) {
        PHOENIX::print::warn( "No system font found - falling back to the ImGui default font (special characters may render as '?')" );
        return;
    }
    std::string bold_path = findExistingFont( bold_candidates, std::size( bold_candidates ) );
    if ( bold_path.empty() ) bold_path = path;
    const std::string sym_path = findExistingFont( symbol_candidates, std::size( symbol_candidates ) );

    ImGuiIO& io = ImGui::GetIO();

    static const ImWchar ranges[] = {
        0x0020, 0x00FF, ///< Basic Latin + Latin-1 Supplement (¹ ² µ …)
        0x0100, 0x017F, ///< Latin Extended-A (h with stroke)
        0x03B0, 0x03FF, ///< Greek (γ …)
        0x2000, 0x2BFF, ///< punctuation, superscripts (⁻), arrows, dingbats (✓ ✗)
        0xFB00, 0xFB06, ///< Latin ligatures
        0,
    };
    static const ImWchar icon_ranges[] = {
        0xE000, 0xF8FF, ///< Private Use Area: every FontAwesome glyph
        0,
    };
    static const ImWchar sym_ranges[] = {
        0x0020, 0xD7FF, ///< BMP below the PUA
        0xF900, 0xFFFF, ///< BMP above the PUA (the PUA itself belongs to the icon font)
        0,
    };

    const auto addFace = [&]( const std::string& file, float size, bool with_icons ) -> ImFont* {
        ImFont* face = io.Fonts->AddFontFromFileTTF( file.c_str(), size, nullptr, ranges );
        if ( !face ) return nullptr;
        if ( with_icons ) {
            ImFontConfig cfg;
            cfg.MergeMode            = true;
            cfg.FontDataOwnedByAtlas = false; ///< the byte vector is a static global
            if ( !io.Fonts->AddFontFromMemoryTTF( PHOENIX::Misc::Resources::fa_solid_900_ttf.data(),
                                                   (int)PHOENIX::Misc::Resources::fa_solid_900_ttf.size(), size, &cfg,
                                                   icon_ranges ) )
                PHOENIX::print::warn( "Failed to merge FontAwesome icon font" );
        }
        if ( !sym_path.empty() ) {
            ImFontConfig cfg;
            cfg.MergeMode = true;
            if ( !io.Fonts->AddFontFromFileTTF( sym_path.c_str(), size, &cfg, sym_ranges ) )
                PHOENIX::print::warn( "Failed to merge symbol font: " + sym_path );
        }
        return face;
    };

    ImFont* regular = addFace( path, 18.0f, true );
    if ( !regular ) {
        PHOENIX::print::warn( "Failed to load UI font: " + path + " - keeping the ImGui default font" );
        return;
    }
    UiFontSet set;
    set.face[(int)UiFont::Regular] = regular;
    set.face[(int)UiFont::Bold]    = addFace( bold_path, 18.0f, true );
    set.face[(int)UiFont::Title]   = addFace( bold_path, 22.0f, true );
    set.face[(int)UiFont::Small]   = addFace( path, 15.0f, true );
    set.face[(int)UiFont::Tiny]    = addFace( path, 13.0f, true );
    uiFontRegistry()[io.Fonts]     = set;

    io.FontDefault = regular;

    PHOENIX::print::info( "Loaded UI font: " + path + " (bold: " + bold_path + ")" );

    (void)ImGui::SFML::UpdateFontTexture();
}

}

#endif
