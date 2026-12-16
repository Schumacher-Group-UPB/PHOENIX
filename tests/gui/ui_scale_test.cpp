/**
 * @file ui_scale_test.cpp
 * @brief Pins the UI scale rules (gui/core/ui_scale.hpp): the automatic pick, the startup precedence, the project
 * request and the persisted text.
 */

#include <cmath>
#include <cstdio>
#include <optional>

#include "gui/core/ui_scale.hpp"

using namespace PHOENIX::Gui;

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK( cond, msg )                                               \
    do {                                                                 \
        ++g_checks;                                                      \
        if ( !( cond ) ) {                                               \
            ++g_failures;                                                \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                                \
    } while ( 0 )

/**
 * @brief Closeness for the factors, which are short decimals.
 * @param[in] a [double] Value.
 * @param[in] b [double] Expected value.
 * @return [bool] True when they agree to 1e-12.
 */
static bool near( double a, double b ) {
    return std::fabs( a - b ) <= 1e-12;
}

/**
 * @brief Builds an environment.
 * @param[in] dpi [double] Monitor DPI, 0 for unknown.
 * @param[in] gdk [const char*] GDK_SCALE value, "" for unset.
 * @param[in] qt [const char*] QT_SCALE_FACTOR value, "" for unset.
 * @param[in] height [unsigned] Desktop height, 0 for unknown.
 * @return [UiScaleEnv] The environment.
 */
static UiScaleEnv env( double dpi, const char* gdk, const char* qt, unsigned height ) {
    UiScaleEnv e;
    e.dpi            = dpi;
    e.gdk_scale      = gdk;
    e.qt_scale       = qt;
    e.desktop_height = height;
    return e;
}

/**
 * @brief Pins the automatic pick: DPI first, then GDK_SCALE, QT_SCALE_FACTOR, then the desktop height.
 */
static void testAuto() {
    std::printf( "-- unit: auto scale --\n" );
    CHECK( near( autoUiScale( env( 96, "", "", 2160 ) ), 1.0 ), "96 DPI is 100 % even on a 4K desktop" );
    CHECK( near( autoUiScale( env( 144, "2", "", 0 ) ), 1.5 ), "144 DPI is 150 % and wins over GDK_SCALE" );
    CHECK( near( autoUiScale( env( 120, "", "", 0 ) ), 1.25 ), "120 DPI is 125 %" );
    CHECK( near( autoUiScale( env( 480, "", "", 0 ) ), 3.0 ), "a DPI above the range clamps to 3" );
    CHECK( near( autoUiScale( env( 0, "2", "1.5", 1080 ) ), 2.0 ), "GDK_SCALE wins over QT_SCALE_FACTOR and the height" );
    CHECK( near( autoUiScale( env( 0, "", "1.75", 1080 ) ), 1.75 ), "QT_SCALE_FACTOR without GDK_SCALE" );
    CHECK( near( autoUiScale( env( 0, "abc", "1.5", 0 ) ), 1.5 ), "an invalid GDK_SCALE is skipped" );
    CHECK( near( autoUiScale( env( 0, "0", "", 2160 ) ), 1.5 ), "a zero GDK_SCALE is skipped" );
    CHECK( near( autoUiScale( env( 0, "2x", "", 0 ) ), 1.0 ), "a partially numeric value is skipped" );
    CHECK( near( autoUiScale( env( 0, "", "", 2880 ) ), 2.0 ), "2880 px high is 200 %" );
    CHECK( near( autoUiScale( env( 0, "", "", 2160 ) ), 1.5 ), "2160 px high is 150 %" );
    CHECK( near( autoUiScale( env( 0, "", "", 2159 ) ), 1.25 ), "just under 2160 px is 125 %" );
    CHECK( near( autoUiScale( env( 0, "", "", 1440 ) ), 1.25 ), "1440 px high is 125 %" );
    CHECK( near( autoUiScale( env( 0, "", "", 1080 ) ), 1.0 ), "1080 px high is 100 %" );
    CHECK( near( autoUiScale( env( 0, "", "", 0 ) ), 1.0 ), "nothing known is 100 %" );
}

/**
 * @brief Pins the startup precedence: explicit `--ui-scale`, then the persisted setting, then Auto.
 */
static void testPrecedence() {
    std::printf( "-- unit: startup precedence --\n" );
    const UiScaleSetting persisted{ false, 1.25 };
    const UiScaleSetting a = startupUiScaleSetting( 2.0, persisted );
    CHECK( !a.automatic && near( a.value, 2.0 ), "an explicit --ui-scale wins over the persisted setting" );
    const UiScaleSetting b = startupUiScaleSetting( std::nullopt, persisted );
    CHECK( b == persisted, "without --ui-scale the persisted setting applies" );
    const UiScaleSetting c = startupUiScaleSetting( std::nullopt, UiScaleSetting{} );
    CHECK( c.automatic, "a persisted auto stays auto" );
    const UiScaleSetting d = startupUiScaleSetting( std::nullopt, std::nullopt );
    CHECK( d.automatic, "nothing given and nothing persisted is auto" );
    const UiScaleSetting e = startupUiScaleSetting( 9.0, std::nullopt );
    CHECK( !e.automatic && near( e.value, 3.0 ), "an explicit factor is clamped" );
    CHECK( near( effectiveUiScale( d, 1.5 ), 1.5 ), "auto resolves to the auto pick" );
    CHECK( near( effectiveUiScale( persisted, 1.5 ), 1.25 ), "a fixed factor ignores the auto pick" );

    const auto p1 = projectUiScaleRequest( "1.5", false );
    CHECK( p1 && !p1->automatic && near( p1->value, 1.5 ), "a project's factor is requested" );
    CHECK( !projectUiScaleRequest( "1.5", true ), "an explicit --ui-scale keeps a project from changing the scale" );
    const auto p2 = projectUiScaleRequest( "auto", false );
    CHECK( p2 && p2->automatic, "a project's auto is requested" );
    CHECK( !projectUiScaleRequest( "", false ), "a project without a scale requests nothing" );
    CHECK( !projectUiScaleRequest( "huge", false ), "an invalid project value requests nothing" );
}

/**
 * @brief Pins the persisted text and its round trip.
 */
static void testText() {
    std::printf( "-- unit: persisted text --\n" );
    CHECK( formatUiScaleSetting( UiScaleSetting{} ) == "auto", "auto is written as auto" );
    CHECK( formatUiScaleSetting( UiScaleSetting{ false, 1.5 } ) == "1.5", "1.5 is written without trailing zeros" );
    CHECK( formatUiScaleSetting( UiScaleSetting{ false, 1.25 } ) == "1.25", "1.25 keeps its digits" );
    CHECK( formatUiScaleSetting( UiScaleSetting{ false, 0.1 } ) == "0.5", "a factor below the range is written clamped" );
    for ( double v : { 0.5, 0.75, 1.0, 1.1, 1.25, 1.5, 2.0, 2.75, 3.0 } ) {
        const auto back = parseUiScaleSetting( formatUiScaleSetting( UiScaleSetting{ false, v } ) );
        CHECK( back && !back->automatic && near( back->value, v ), "a factor survives the round trip" );
    }
    const auto a = parseUiScaleSetting( "auto" );
    CHECK( a && a->automatic, "auto parses" );
    const auto big = parseUiScaleSetting( "5" );
    CHECK( big && near( big->value, 3.0 ), "a factor above the range is clamped on read" );
    CHECK( !parseUiScaleSetting( "" ), "empty is rejected" );
    CHECK( !parseUiScaleSetting( "-1" ), "a negative factor is rejected" );
    CHECK( !parseUiScaleSetting( "1.5 " ), "trailing text is rejected" );
    CHECK( !parseUiScaleSetting( "Auto" ), "auto is case-sensitive" );
    CHECK( !parseUiScaleSetting( "nan" ), "NaN is rejected" );
    CHECK( near( clampUiScale( 0.0 ), 1.0 ), "zero clamps to 1" );
    CHECK( near( clampUiScale( INFINITY ), 1.0 ), "infinity clamps to 1" );
    CHECK( ( UiScaleSetting{ true, 1.0 } == UiScaleSetting{ true, 2.0 } ), "two autos are equal whatever the stale value" );
    CHECK( !( UiScaleSetting{ false, 1.0 } == UiScaleSetting{ false, 2.0 } ), "different factors differ" );
}

/**
 * @brief Pins the startup read of imgui.ini: only the UiScale line of the PHOENIX preferences section counts.
 */
static void testIni() {
    std::printf( "-- unit: imgui.ini parse --\n" );
    CHECK( !parsePersistedUiScale( "" ), "an empty ini has no setting" );
    const auto a = parsePersistedUiScale( "[Window][A]\nPos=1,2\n\n[PHOENIX][Preferences]\nUiScale=1.5\n\n[Docking][Data]\n" );
    CHECK( a && !a->automatic && near( a->value, 1.5 ), "the section is found between ImGui sections" );
    const auto b = parsePersistedUiScale( "[PHOENIX][Preferences]\r\nUiScale=auto\r\n" );
    CHECK( b && b->automatic, "CRLF line endings are accepted" );
    CHECK( !parsePersistedUiScale( "[Window][X]\nUiScale=2\n" ), "a UiScale line outside the section is ignored" );
    CHECK( !parsePersistedUiScale( "[PHOENIX][Other]\nUiScale=2\n" ), "another PHOENIX entry is ignored" );
    CHECK( !parsePersistedUiScale( "[PHOENIX][Preferences]\nUiScale=big\n" ), "an invalid value is ignored" );
    const auto c = parsePersistedUiScale( "[PHOENIX][Preferences]\nUiScale=1.25\nUiScale=bad\nUiScale=2\n" );
    CHECK( c && near( c->value, 2.0 ), "the last valid line wins" );
}

/**
 * @brief Entry point.
 * @return [int] 0 when every check passed.
 */
int main() {
    testAuto();
    testPrecedence();
    testText();
    testIni();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
