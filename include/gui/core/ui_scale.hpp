#pragma once

/**
 * @file ui_scale.hpp
 * @brief The UI scale preference: its setting ("auto" or a factor), the automatic pick, the startup precedence
 * and the runtime state the GUI applies between frames.
 *
 * The rules are pure functions without ImGui or SFML, so they are unit-testable. The platform query that feeds
 * autoUiScale() (monitor DPI, environment, desktop size) is queryUiScaleEnv(), available in SFML builds only.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>

#ifdef SFML_RENDER
#include <SFML/Window/WindowHandle.hpp>
#endif

namespace PHOENIX::Gui {

constexpr double kUiScaleMin = 0.5; ///< Smallest UI scale factor, the lower bound of `--ui-scale`.
constexpr double kUiScaleMax = 3.0; ///< Largest UI scale factor, the upper bound of `--ui-scale`.

/**
 * @brief The UI scale the user chose: automatic, or a fixed factor.
 */
struct UiScaleSetting {
    bool   automatic = true; ///< Follow the display (autoUiScale()); @ref value is ignored while set.
    double value     = 1.0;  ///< Fixed factor, used when @ref automatic is false.

    /**
     * @brief Member-wise equality.
     * @param[in] o [const UiScaleSetting&] Setting to compare with.
     * @return [bool] True when both are automatic, or both are fixed at the same factor.
     */
    bool operator==( const UiScaleSetting& o ) const {
        return automatic == o.automatic && ( automatic || value == o.value );
    }
};

/**
 * @brief Clamps a factor to [kUiScaleMin, kUiScaleMax]; a non-finite or non-positive factor becomes 1.
 * @param[in] s [double] Factor.
 * @return [double] The usable factor.
 */
inline double clampUiScale( double s ) {
    if ( !std::isfinite( s ) || s <= 0.0 ) return 1.0;
    return std::clamp( s, kUiScaleMin, kUiScaleMax );
}

/**
 * @brief Parses a positive number that fills the whole string.
 * @param[in] text [const std::string&] Text such as "1.5"; leading spaces are skipped, trailing ones are not accepted.
 * @return [std::optional<double>] The number, or nothing when the text is empty, partial, non-finite or not positive.
 */
inline std::optional<double> parsePositiveNumber( const std::string& text ) {
    if ( text.empty() ) return std::nullopt;
    char*        end = nullptr;
    const double v   = std::strtod( text.c_str(), &end );
    if ( end != text.c_str() + text.size() || !std::isfinite( v ) || v <= 0.0 ) return std::nullopt;
    return v;
}

/**
 * @brief The persisted text of a setting: `auto`, or the clamped factor with up to four significant digits.
 * @param[in] s [const UiScaleSetting&] Setting.
 * @return [std::string] "auto" or a number such as "1.5".
 */
inline std::string formatUiScaleSetting( const UiScaleSetting& s ) {
    if ( s.automatic ) return "auto";
    char buf[32];
    std::snprintf( buf, sizeof( buf ), "%.4g", clampUiScale( s.value ) );
    return buf;
}

/**
 * @brief Inverse of formatUiScaleSetting(); a factor out of range is clamped.
 * @param[in] text [const std::string&] "auto" or a positive number.
 * @return [std::optional<UiScaleSetting>] The setting, or nothing when the text is neither.
 */
inline std::optional<UiScaleSetting> parseUiScaleSetting( const std::string& text ) {
    if ( text == "auto" ) return UiScaleSetting{};
    const auto v = parsePositiveNumber( text );
    if ( !v ) return std::nullopt;
    return UiScaleSetting{ false, clampUiScale( *v ) };
}

constexpr const char* kUiScaleIniSection = "[PHOENIX][Preferences]"; ///< imgui.ini section that holds the persisted UI scale.
constexpr const char* kUiScaleIniKey     = "UiScale=";               ///< Line prefix of the persisted UI scale inside that section.

/**
 * @brief Reads the persisted UI scale out of imgui.ini text without ImGui.
 * Only the `UiScale=` line of the `[PHOENIX][Preferences]` section counts; every other section is ignored, and
 * line endings may be LF or CRLF. The last valid line wins, as when ImGui reads a repeated key.
 * @param[in] ini_text [const std::string&] Whole imgui.ini text; may be empty.
 * @return [std::optional<UiScaleSetting>] The persisted setting, or nothing when there is no valid one.
 */
inline std::optional<UiScaleSetting> parsePersistedUiScale( const std::string& ini_text ) {
    std::optional<UiScaleSetting> found;
    std::istringstream            in( ini_text );
    std::string                   line;
    bool                          in_section = false;
    const std::string             key        = kUiScaleIniKey;
    while ( std::getline( in, line ) ) {
        if ( !line.empty() && line.back() == '\r' ) line.pop_back();
        if ( !line.empty() && line[0] == '[' ) {
            in_section = line == kUiScaleIniSection;
            continue;
        }
        if ( in_section && line.compare( 0, key.size(), key ) == 0 )
            if ( const auto s = parseUiScaleSetting( line.substr( key.size() ) ) ) found = s;
    }
    return found;
}

/**
 * @brief What the automatic scale is derived from.
 */
struct UiScaleEnv {
    double      dpi            = 0.0; ///< Monitor DPI of the main window, or of the primary monitor before the window exists (Windows); 0 when unknown.
    std::string gdk_scale;            ///< Value of the GDK_SCALE environment variable, empty when unset.
    std::string qt_scale;             ///< Value of the QT_SCALE_FACTOR environment variable, empty when unset.
    unsigned    desktop_height = 0;   ///< Height of the desktop video mode in pixels, or 0 when unknown.
};

/**
 * @brief The automatic UI scale.
 * The first source that is available wins: the monitor DPI / 96; a positive GDK_SCALE; a positive
 * QT_SCALE_FACTOR; the desktop height (at least 2880 px gives 2, 2160 px 1.5, 1440 px 1.25, otherwise 1).
 * The result is clamped to the `--ui-scale` range.
 * @param[in] env [const UiScaleEnv&] The inputs.
 * @return [double] The factor Auto applies.
 */
inline double autoUiScale( const UiScaleEnv& env ) {
    if ( env.dpi > 0.0 ) return clampUiScale( env.dpi / 96.0 );
    if ( const auto gdk = parsePositiveNumber( env.gdk_scale ) ) return clampUiScale( *gdk );
    if ( const auto qt = parsePositiveNumber( env.qt_scale ) ) return clampUiScale( *qt );
    if ( env.desktop_height >= 2880 ) return 2.0;
    if ( env.desktop_height >= 2160 ) return 1.5;
    if ( env.desktop_height >= 1440 ) return 1.25;
    return 1.0;
}

/**
 * @brief The setting in effect at startup: an explicit `--ui-scale` wins, then the value persisted in imgui.ini, then Auto.
 * @param[in] cli [std::optional<double>] The `--ui-scale` factor when it was given on the command line.
 * @param[in] persisted [const std::optional<UiScaleSetting>&] The setting read from imgui.ini, if any.
 * @return [UiScaleSetting] The setting to apply.
 */
inline UiScaleSetting startupUiScaleSetting( std::optional<double> cli, const std::optional<UiScaleSetting>& persisted ) {
    if ( cli ) return UiScaleSetting{ false, clampUiScale( *cli ) };
    if ( persisted ) return *persisted;
    return UiScaleSetting{};
}

/**
 * @brief The setting a loaded project asks for, if it may be applied.
 * @param[in] stored [const std::string&] The project's `ui_scale` value; empty when the project stores none.
 * @param[in] cli_explicit [bool] Whether `--ui-scale` was given on the command line, which keeps precedence.
 * @return [std::optional<UiScaleSetting>] The setting to request, or nothing when there is none, it is invalid, or the command line wins.
 */
inline std::optional<UiScaleSetting> projectUiScaleRequest( const std::string& stored, bool cli_explicit ) {
    if ( cli_explicit ) return std::nullopt;
    return parseUiScaleSetting( stored );
}

/**
 * @brief The factor a setting resolves to.
 * @param[in] s [const UiScaleSetting&] Setting.
 * @param[in] auto_scale [double] What Auto currently picks (autoUiScale()).
 * @return [double] The clamped factor.
 */
inline double effectiveUiScale( const UiScaleSetting& s, double auto_scale ) {
    return clampUiScale( s.automatic ? auto_scale : s.value );
}

/**
 * @brief The UI scale state of the GUI, held in GuiContext.
 * Windows only raise @ref pending; GuiApp applies it between frames, rebuilding the font atlas and the style of
 * every surface at the new factor (see ImGuiSurface::refreshAppearance()).
 */
struct UiScaleState {
    UiScaleSetting                setting;            ///< The setting in effect.
    std::optional<UiScaleSetting> persisted;          ///< The setting stored in imgui.ini: read at startup (parsePersistedUiScale()), replaced by every applied request. Not touched by `--ui-scale`.
    double                        auto_scale = 1.0;   ///< What Auto picks for the main window's display now; refreshed at most once a second while Auto is active or Preferences is open.
    bool                          cli_explicit = false; ///< `--ui-scale` was given on the command line: it overrides the persisted value at startup and a loaded project's value.
    std::optional<UiScaleSetting> pending;            ///< A change requested during the frame (Preferences, project load), applied and persisted by GuiApp at the next frame boundary.
};

#ifdef SFML_RENDER
/**
 * @brief Collects the inputs of autoUiScale() for a window, or for the primary display before any window exists.
 * On Windows the process is first made per-monitor DPI aware (SetProcessDpiAwareness, the same call SFML makes when it
 * creates its first window, which then has no effect), so no DPI is virtualised to 96. The DPI is the monitor DPI of
 * @p window (GetDpiForWindow), or with a null handle the system DPI of the screen, which is the primary monitor's.
 * GDK_SCALE and QT_SCALE_FACTOR are always read; the desktop video mode only when no DPI is known (always outside
 * Windows), because it is the slowest query.
 * @param[in] window [sf::WindowHandle] Native handle of the main window; null before it is created.
 * @return [UiScaleEnv] The inputs.
 */
UiScaleEnv queryUiScaleEnv( sf::WindowHandle window );
#endif

}
