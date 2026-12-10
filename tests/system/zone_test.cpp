/**
 * @file zone_test.cpp
 * @brief Tests of the refinement-zone model: `--zone` grammar and round trip, coordinates, `auto` stacks,
 * validation rules, atlas packing, transfer tables and their equality with the NumPy reference
 * (fixtures written by tests/zones/export_tables.py).
 * @note The command-line checks run the built executable and are skipped with a notice when it is missing.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "solver/iterator/scheme_specs.hpp"
#include "system/patch_hierarchy.hpp"
#include "system/zone_edit.hpp"
#include "system/zone_spec.hpp"

#ifndef PHOENIX_TEST_EXE
    #define PHOENIX_TEST_EXE "PHOENIX_GUI"
#endif
#ifndef PHOENIX_ZONE_FIXTURES
    #define PHOENIX_ZONE_FIXTURES "tests/system/zone_fixtures"
#endif

using namespace PHOENIX::Zones;

namespace {

int g_failures = 0; ///< Number of failed checks.
int g_checks   = 0; ///< Number of checks run.

/**
 * @brief Records one check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const std::string&] Description printed on failure.
 */
void check( bool ok, const std::string& what ) {
    ++g_checks;
    if ( ok ) return;
    ++g_failures;
    std::printf( "FAIL: %s\n", what.c_str() );
}

/**
 * @brief Checks that a callable throws a ZoneError whose message contains a text.
 * @param[in] what [const std::string&] Description of the case.
 * @param[in] needle [const std::string&] Text the message must contain.
 * @param[in] fn [const std::function<void()>&] Callable expected to throw.
 */
void expectError( const std::string& what, const std::string& needle, const std::function<void()>& fn ) {
    try {
        fn();
    } catch ( const ZoneError& e ) {
        check( std::string( e.what() ).find( needle ) != std::string::npos, what + ": message '" + e.what() + "' lacks '" + needle + "'" );
        return;
    } catch ( const std::exception& e ) {
        check( false, what + ": wrong exception type: " + e.what() );
        return;
    }
    check( false, what + ": expected an error, none was thrown" );
}

/**
 * @brief Splits text at spaces.
 * @param[in] text [const std::string&] Text to split.
 * @return [std::vector<std::string>] Tokens.
 */
std::vector<std::string> words( const std::string& text ) {
    std::istringstream iss( text );
    std::vector<std::string> out;
    for ( std::string w; iss >> w; ) out.push_back( w );
    return out;
}

/**
 * @brief Parses the tokens of one clause.
 * @param[in] text [const std::string&] Tokens after `--zone`.
 * @return [ZoneRequest] The request.
 */
ZoneRequest parse( const std::string& text ) { return parseZoneTokens( words( text ) ); }

/**
 * @brief Grid with unit base spacing: `n` cells, `L = n - 1`.
 * @param[in] n [int] Cells per axis.
 * @param[in] periodic [bool] Both axes periodic.
 * @return [GridSpec] The grid.
 */
GridSpec unitGrid( int n, bool periodic ) { return GridSpec{ n, n, double( n - 1 ), double( n - 1 ), periodic, periodic }; }

/**
 * @brief Rules of an RK4 run with the five-point stencil (ring 18, nesting distance 11).
 * @return [ZoneRules] The rules.
 */
ZoneRules rk4Rules() { return ZoneRules{}; }

/**
 * @brief Whether validation accepts a zone list.
 * @param[in] zones [const std::vector<Zone>&] Zones.
 * @param[in] grid [const GridSpec&] Grid.
 * @param[in] rules [const ZoneRules&] Rules.
 * @return [bool] true when no error is thrown.
 */
bool valid( const std::vector<Zone>& zones, const GridSpec& grid, const ZoneRules& rules = rk4Rules() ) {
    try {
        validateZones( zones, grid, rules );
        return true;
    } catch ( const ZoneError& ) {
        return false;
    }
}

/**
 * @brief Tests the grammar: three forms, unit reader, error messages, round trip.
 */
void testParse() {
    ZoneRequest r = parse( "x4 cells 3 4 30 40" );
    check( r.form == ZoneForm::Cells && r.level == 2 && r.x0 == 3 && r.y0 == 4 && r.x1 == 30 && r.y1 == 40, "cells form" );
    r = parse( "x2 cells -5 0 8 9" );
    check( r.x0 == -5 && r.level == 1, "cells accept negative starts (periodic wrap)" );
    r = parse( "x8 pos -2.5 3 width 10 12" );
    check( r.form == ZoneForm::Pos && r.level == 3 && r.X == -2.5 && r.Y == 3 && r.W == 10 && r.H == 12, "pos form" );
    r = parse( "auto x4" );
    check( r.form == ZoneForm::Auto && r.level == 2, "auto form" );

    const QuantityReader doubling = []( const std::string&, const std::string& t ) { return 2 * std::atof( t.c_str() ); };
    r = parseZoneTokens( words( "x2 pos 1 2 width 3 4" ), doubling );
    check( r.X == 2 && r.Y == 4 && r.W == 6 && r.H == 8, "pos/width values go through the quantity reader" );

    expectError( "factor 3", "power of two", [] { parse( "x3 cells 1 2 3 4" ); } );
    expectError( "factor 1", "power of two", [] { parse( "x1 cells 1 2 3 4" ); } );
    expectError( "factor 0", "power of two", [] { parse( "x0 cells 1 2 3 4" ); } );
    expectError( "factor 6", "power of two", [] { parse( "x6 cells 1 2 3 4" ); } );
    expectError( "factor text", "refinement factor", [] { parse( "four cells 1 2 3 4" ); } );
    expectError( "factor too fine", "finest supported", [] { parse( "x128 cells 1 2 3 4" ); } );
    expectError( "no tokens", "needs a factor", [] { parse( "" ); } );
    expectError( "no form", "needs", [] { parse( "x2" ); } );
    expectError( "unknown form", "unknown form", [] { parse( "x2 box 1 2 3 4" ); } );
    expectError( "short cells", "four base-cell values", [] { parse( "x2 cells 1 2 3" ); } );
    expectError( "fractional cells", "integer", [] { parse( "x2 cells 1 2 3.5 4" ); } );
    expectError( "pos without width", "width", [] { parse( "x2 pos 1 2 3 4" ); } );
    expectError( "pos non-number", "number", [] { parse( "x2 pos a 2 width 3 4" ); } );
    expectError( "auto without factor", "needs a factor", [] { parse( "auto" ); } );
    expectError( "auto extra word", "unknown option 'x4'", [] { parse( "auto x2 x4" ); } );

    r = parse( "auto x2" );
    check( r.core == 1.0 && r.margin == 0 && r.min_cells == 0 && r.max_cells == 0, "auto options default to the plain stack" );
    r = parse( "auto x8 core 1.5 margin 3 min 12 max 40" );
    check( r.level == 3 && r.core == 1.5 && r.margin == 3 && r.min_cells == 12 && r.max_cells == 40, "auto options core, margin, min, max" );
    r = parse( "auto x4 max 30 core 2" );
    check( r.core == 2 && r.max_cells == 30 && r.min_cells == 0, "auto options come in any order" );
    expectError( "auto unknown option", "unknown option 'size'", [] { parse( "auto x4 size 3" ); } );
    expectError( "auto repeated option", "given twice", [] { parse( "auto x4 core 1 core 2" ); } );
    expectError( "auto option without value", "needs a value", [] { parse( "auto x4 margin" ); } );
    expectError( "auto core not positive", "core must be positive", [] { parse( "auto x4 core 0" ); } );
    expectError( "auto core text", "expected a number", [] { parse( "auto x4 core wide" ); } );
    expectError( "auto margin negative", "margin must be", [] { parse( "auto x4 margin -1" ); } );
    expectError( "auto margin fractional", "integer", [] { parse( "auto x4 margin 1.5" ); } );
    expectError( "auto min zero", "at least 1", [] { parse( "auto x4 min 0" ); } );
    expectError( "auto max below min", "smaller than min", [] { parse( "auto x4 min 20 max 10" ); } );

    const std::vector<Zone> zones = { Zone{ 1, 3, 4, 30, 40 }, Zone{ 3, -2, 0, 5, 7 } };
    for ( const Zone& z : zones ) {
        const std::vector<std::string> t = words( formatZone( z ) );
        check( t.size() > 1 && t[0] == "--zone", "formatZone starts with --zone" );
        const ZoneResolution res = resolveZones( { parseZoneTokens( std::vector<std::string>( t.begin() + 1, t.end() ) ) }, {}, unitGrid( 64, true ), 18 );
        check( res.zones.size() == 1 && res.zones[0] == z, "formatZone/parse round trip: " + describeZone( z ) );
    }
    check( formatZones( zones ) == "--zone x2 cells 3 4 30 40\n--zone x8 cells -2 0 5 7\n", "formatZones writes one line per zone in order" );
}

/**
 * @brief Tests the level coordinates and the ring and nesting widths.
 */
void testCoordinates() {
    const GridSpec g{ 11, 21, 10.0, 40.0, false, true };
    check( std::abs( cellSpacing( g, 0, 0 ) - 1.0 ) < 1e-14 && std::abs( cellSpacing( g, 1, 0 ) - 2.0 ) < 1e-14, "dx0 = L/(N-1) per axis" );
    check( std::abs( cellSpacing( g, 0, 2 ) - 0.25 ) < 1e-14, "level spacing = dx0 / 2^l" );
    check( levelCells( g, 0, 3 ) == 88 && levelCells( g, 1, 1 ) == 42, "cells per level = N * 2^l" );
    for ( int i = 0; i < 11; ++i ) check( std::abs( cellCentre( g, 0, 0, i ) - ( -5.0 + i ) ) < 1e-12, "base cell centre is the node" );
    check( std::abs( cellCentre( g, 0, 1, 0 ) - ( -5.25 ) ) < 1e-12 && std::abs( cellCentre( g, 0, 1, 1 ) - ( -4.75 ) ) < 1e-12,
           "children of node i sit at x_i -+ dx0/4" );
    check( std::abs( cellCentre( g, 0, 2, 5 ) - ( -5.0 - 0.5 + 5.5 * 0.25 ) ) < 1e-12, "level 2 formula" );
    check( std::abs( cellCentre( g, 1, 0, 20 ) - 20.0 ) < 1e-12, "y axis uses its own length" );
    for ( int l = 0; l < 4; ++l ) {
        const long n = levelCells( g, 0, l );
        bool symmetric = true;
        for ( long c = 0; c < n; ++c ) symmetric = symmetric && std::abs( cellCentre( g, 0, l, c ) + cellCentre( g, 0, l, n - 1 - c ) ) < 1e-12;
        check( symmetric, "level lattice is symmetric about the domain centre" );
    }

    check( ringWidth( 4, 1 ) == 18 && ringWidth( 7, 1 ) == 30 && ringWidth( 13, 1 ) == 54 && ringWidth( 4, 2 ) == 34, "ring width 4*k*r+2" );
    check( nestingDistance( 18 ) == 11 && nestingDistance( 30 ) == 17 && nestingDistance( 54 ) == 29, "nesting distance matches the plan table" );
    check( restrictionFor( true ) == RestrictionKind::Mean && restrictionFor( false ) == RestrictionKind::Order4, "restriction kind by noise" );
}

/**
 * @brief Tests snapping of `pos` zones and the resolution of `auto` stacks.
 */
void testResolve() {
    const GridSpec g = unitGrid( 101, false );
    ZoneResolution r = resolveZones( { parse( "x2 pos 0 0 width 10 10" ) }, {}, g, 18 );
    check( r.zones.size() == 1 && r.zones[0] == Zone{ 1, 45, 45, 56, 56 }, "pos snaps to the cells whose area it touches" );
    r = resolveZones( { parse( "x2 pos 0 0 width 9.5 9.5" ) }, {}, g, 18 );
    check( r.zones[0] == Zone{ 1, 45, 45, 56, 56 }, "pos snaps outward" );
    r = resolveZones( { parse( "x2 pos 0 0 width 11 11" ) }, {}, g, 18 );
    check( r.zones[0] == Zone{ 1, 45, 45, 56, 56 }, "an edge on a cell boundary adds no cell" );
    r = resolveZones( { parse( "x2 pos 10 -20 width 4 6" ) }, {}, g, 18 );
    check( r.zones[0] == Zone{ 1, 58, 27, 63, 34 } || r.zones[0].x0 == 58, "pos with centre offset: x is the column" );
    expectError( "pos size", "positive", [&] { resolveZones( { parse( "x2 pos 0 0 width 0 5" ) }, {}, g, 18 ); } );

    const GridSpec big = unitGrid( 257, false );
    const auto stack = [&]( const std::vector<EnvelopeFootprint>& fps, int factor_level, const GridSpec& grid ) {
        return resolveZones( { ZoneRequest{ ZoneForm::Auto, factor_level, 0, 0, 0, 0, 0, 0, 0, 0 } }, fps, grid, 18 );
    };
    r = stack( { { "pulse", 0, 0, 10, 10 } }, 2, big );
    check( r.zones.size() == 2 && r.zones[0] == Zone{ 1, 111, 111, 146, 146 } && r.zones[1] == Zone{ 2, 118, 118, 139, 139 },
           "auto x4: finest = pos +- width, x2 grown by ceil((11+2)/2) = 7 base cells" );
    check( r.warnings.empty() && valid( r.zones, big ), "an interior stack is clipped by nothing and valid" );
    const auto optioned = [&]( const char* options, int level, const EnvelopeFootprint& fp, const GridSpec& grid ) {
        return resolveZones( { parse( ( "auto x" + std::to_string( 1 << level ) + " " + options ).c_str() ) }, { fp }, grid, 18 );
    };
    r = optioned( "core 2", 2, { "pulse", 0, 0, 10, 10 }, big );
    check( r.zones.size() == 2 && r.zones[1] == Zone{ 2, 108, 108, 149, 149 } && r.zones[0] == Zone{ 1, 101, 101, 156, 156 } && valid( r.zones, big ),
           "core 2 doubles the half-width of the finest zone, the coarser zone grows by the same reserve" );
    r = optioned( "core 0.5", 2, { "pulse", 0, 0, 10, 10 }, big );
    check( r.zones.size() == 2 && r.zones[1] == Zone{ 2, 123, 123, 134, 134 }, "core 0.5 halves it" );
    r = optioned( "margin 3", 2, { "pulse", 0, 0, 10, 10 }, big );
    check( r.zones.size() == 2 && r.zones[1] == Zone{ 2, 118, 118, 139, 139 } && r.zones[0] == Zone{ 1, 108, 108, 149, 149 },
           "margin adds base cells to every coarser zone and leaves the finest alone" );
    r = optioned( "min 40", 2, { "pulse", 0, 0, 10, 10 }, big );
    check( r.zones.size() == 2 && r.zones[1].x1 - r.zones[1].x0 == 40 && r.zones[1].y1 - r.zones[1].y0 == 40 &&
               r.zones[1].x0 + r.zones[1].x1 == 258 && valid( r.zones, big ),
           "min grows the finest zone around its centre" );
    r = optioned( "max 10", 2, { "pulse", 0, 0, 10, 10 }, big );
    check( r.zones.size() == 2 && r.zones[1].x1 - r.zones[1].x0 == 10 && r.zones[1].y1 - r.zones[1].y0 == 10 &&
               r.zones[1].x0 + r.zones[1].x1 == 256,
           "max cuts the finest zone around its centre" );
    r = optioned( "min 5 max 100", 2, { "pulse", 0, 0, 10, 10 }, big );
    check( r.zones[1] == Zone{ 2, 118, 118, 139, 139 }, "limits that are not hit change nothing" );

    r = stack( { { "pulse", 0, 0, 10, 10 } }, 3, big );
    check( r.zones.size() == 3 && r.zones[0] == Zone{ 1, 107, 107, 150, 150 } && r.zones[2] == Zone{ 3, 118, 118, 139, 139 },
           "auto x8: x4 grows by ceil(13/4) = 4, x2 by 7" );
    check( valid( r.zones, big ), "auto x8 stack is valid" );

    r = stack( { { "pulse", -60, 0, 8, 8 }, { "pump", 70, 50, 6, 12 }, { "pulse", -58, 2, 8, 8 } }, 2, big );
    check( r.zones.size() == 6 && valid( r.zones, big ), "several envelopes give several stacks (overlap allowed)" );
    check( r.zones[0].level == 1 && r.zones[1].level == 2 && r.zones[2].level == 1, "stacks are coarse to fine, envelope by envelope" );
    r = stack( { { "a", 0, 0, 10, 10 }, { "b", 0, 0, 10, 10 } }, 2, big );
    check( r.zones.size() == 2, "identical stacks are kept once" );

    r = stack( { { "pump", 0, 0, 70, 5 }, { "pulse", 0, 0, 5, 5 } }, 1, big );
    check( r.zones.size() == 1 && r.notes.size() == 1 && r.notes[0].find( "pump" ) != std::string::npos, "an envelope wider than half the domain gets no zone" );
    r = stack( { { "pump", 0, 0, 5, 65 } }, 1, big );
    check( r.zones.empty() && r.notes.size() == 1, "the half-domain rule applies on either axis (2*65 > 128)" );
    r = stack( { { "pump", 0, 0, 64, 5 } }, 1, big );
    check( r.zones.size() == 1, "exactly half the domain is still allowed" );
    r = stack( { { "point", 0, 0, 0, 0 } }, 1, big );
    check( r.zones.empty() && r.notes.size() == 1, "a point-like envelope gets no zone" );

    r = stack( { { "wall", -120, 0, 5, 5 } }, 1, big );
    check( r.zones.size() == 1 && r.zones[0].x0 == 11 && !r.warnings.empty() && valid( r.zones, big ), "an x2 stack at a wall is clipped to the wall distance" );
    check( r.warnings.size() == 1 && r.warnings[0].find( "x2 zone no longer covers the whole envelope" ) != std::string::npos &&
               r.warnings[0].find( "wanted cells 3 " ) != std::string::npos && r.warnings[0].find( "kept 11 " ) != std::string::npos &&
               r.warnings[0].find( "clipped" ) == std::string::npos,
           "the warning says that the finest zone no longer covers the envelope and gives wanted and kept cells" );
    r = stack( { { "wall", -106, 0, 5, 5 } }, 2, big );
    check( r.zones.size() == 2 && valid( r.zones, big ) && r.warnings.size() == 1 &&
               r.warnings[0].find( "the coarser zones were cut, the x4 zone still covers the whole envelope" ) != std::string::npos,
           "a cut of only the coarser zones is reported as such" );
    r = stack( { { "wall", -120, 0, 5, 5 } }, 2, big );
    check( r.zones.size() == 1 && r.zones[0].level == 1 && !r.warnings.empty() && valid( r.zones, big ),
           "the finer level that no longer fits is dropped with a warning" );
    r = stack( { { "corner", -126, 0, 2, 2 } }, 1, big );
    check( r.zones.empty() && r.warnings.size() == 1, "an emptied stack is dropped with a warning" );
    r = stack( { { "wrap", -126, 0, 5, 5 } }, 2, unitGrid( 257, true ) );
    check( r.zones.size() == 2 && r.zones[1].x0 < 0 && r.warnings.empty() && valid( r.zones, unitGrid( 257, true ) ),
           "a periodic axis lets the stack wrap over the edge" );
    ZoneRules stages13 = rk4Rules();
    stages13.k_max = 13;
    r = resolveZones( { ZoneRequest{ ZoneForm::Auto, 3, 0, 0, 0, 0, 0, 0, 0, 0 } }, { { "wide", 0, 0, 15, 15 } }, unitGrid( 64, true ), ringWidth( 13, 1 ) );
    check( r.zones.size() == 3 && r.zones[0].x1 - r.zones[0].x0 == 64 && valid( r.zones, unitGrid( 64, true ), stages13 ),
           "a grown periodic zone is capped at one period" );

    ZoneRules dp45 = rk4Rules();
    dp45.k_max = 7;
    const int ring7 = ringWidth( 7, 1 );
    r = resolveZones( { ZoneRequest{ ZoneForm::Auto, 1, 0, 0, 0, 0, 0, 0, 0, 0 } }, { { "e", 0, 0, 10, 10 } }, big, ring7 );
    check( r.zones.size() == 1 && valid( r.zones, big, dp45 ), "auto honours the ring of the selected scheme" );
    r = resolveZones( { ZoneRequest{ ZoneForm::Auto, 1, 0, 0, 0, 0, 0, 0, 0, 0 } }, { { "e", -112, 0, 5, 5 } }, big, ring7 );
    check( r.zones.size() == 1 && r.zones[0].x0 == 17, "a larger ring gives a larger wall distance (17 for 7 stages)" );
}

/**
 * @brief Tests each validation rule.
 */
void testValidation() {
    const GridSpec wall = unitGrid( 128, false );
    const GridSpec per = unitGrid( 128, true );
    const std::vector<Zone> good = { Zone{ 1, 40, 40, 80, 80 } };
    check( valid( good, wall ), "a central x2 zone is valid" );
    check( valid( {}, wall ), "no zones is valid" );

    ZoneRules ssfm = rk4Rules();
    ssfm.ssfm = true;
    expectError( "ssfm", "SSFM", [&] { validateZones( good, wall, ssfm ); } );
    check( valid( {}, wall, ssfm ), "SSFM without zones is fine" );

    expectError( "empty", "empty", [&] { validateZones( { Zone{ 1, 40, 40, 40, 80 } }, wall, rk4Rules() ); } );
    expectError( "outside", "leaves the domain", [&] { validateZones( { Zone{ 1, 40, 40, 130, 80 } }, wall, rk4Rules() ); } );
    expectError( "negative", "leaves the domain", [&] { validateZones( { Zone{ 1, -2, 40, 60, 80 } }, wall, rk4Rules() ); } );
    expectError( "period", "longer than one period", [&] { validateZones( { Zone{ 1, 0, 40, 130, 80 } }, per, rk4Rules() ); } );
    expectError( "level 0", "level must lie", [&] { validateZones( { Zone{ 0, 40, 40, 80, 80 } }, wall, rk4Rules() ); } );
    expectError( "level range", "level must lie", [&] { validateZones( { Zone{ 9, 40, 40, 80, 80 } }, wall, rk4Rules() ); } );
    expectError( "missing x2", "There is no x2", [&] { validateZones( { Zone{ 2, 40, 40, 80, 80 } }, wall, rk4Rules() ); } );
    expectError( "missing x4", "There is no x4", [&] { validateZones( { Zone{ 1, 20, 20, 100, 100 }, Zone{ 3, 40, 40, 80, 80 } }, wall, rk4Rules() ); } );

    check( valid( { Zone{ 1, 11, 11, 117, 117 } }, wall ), "wall distance 11 base cells is enough for RK4" );
    expectError( "wall low", "Nesting violated", [&] { validateZones( { Zone{ 1, 10, 40, 80, 80 } }, wall, rk4Rules() ); } );
    expectError( "wall high", "Nesting violated", [&] { validateZones( { Zone{ 1, 40, 40, 80, 118 } }, wall, rk4Rules() ); } );
    check( valid( { Zone{ 1, 0, 0, 128, 128 } }, per ), "a full-period zone on a periodic domain is valid" );
    check( valid( { Zone{ 1, -5, 3, 20, 30 } }, GridSpec{ 128, 128, 127, 127, true, false } ) == false, "a wall in y still applies when x is periodic" );
    check( valid( { Zone{ 1, -5, 20, 20, 50 } }, GridSpec{ 128, 128, 127, 127, true, false } ), "periodic x allows a wrapping zone next to a y wall at distance" );

    const std::vector<Zone> parent = { Zone{ 1, 30, 30, 100, 100 } };
    check( valid( { parent[0], Zone{ 2, 36, 36, 94, 94 } }, wall ), "x4 at the parent distance (ceil(11/2) = 6 base cells) is valid" );
    expectError( "x4 too close", "Nesting violated", [&] { validateZones( { parent[0], Zone{ 2, 35, 36, 94, 94 } }, wall, rk4Rules() ); } );
    expectError( "x4 outside", "Nesting violated", [&] { validateZones( { parent[0], Zone{ 2, 10, 36, 94, 94 } }, wall, rk4Rules() ); } );
    check( valid( { Zone{ 1, 20, 40, 70, 90 }, Zone{ 1, 60, 40, 110, 90 }, Zone{ 2, 40, 55, 90, 75 } }, wall ),
           "an x4 zone may span two overlapping x2 zones" );
    expectError( "x4 over a gap", "Nesting violated", [&] {
        validateZones( { Zone{ 1, 20, 40, 60, 90 }, Zone{ 1, 70, 40, 110, 90 }, Zone{ 2, 40, 55, 90, 75 } }, wall, rk4Rules() );
    } );
    check( valid( { Zone{ 1, 20, 40, 70, 90 }, Zone{ 1, 70, 40, 110, 90 }, Zone{ 2, 40, 55, 90, 75 } }, wall ),
           "touching x2 zones carry an x4 zone across the seam" );
    check( valid( { parent[0], Zone{ 1, 50, 50, 90, 90 }, Zone{ 2, 36, 36, 94, 94 } }, wall ), "overlapping zones of one level are valid" );

    ZoneRules dp = rk4Rules();
    dp.k_max = 7;
    check( valid( { Zone{ 1, 17, 17, 111, 111 } }, wall, dp ) && !valid( { Zone{ 1, 16, 17, 111, 111 } }, wall, dp ), "the wall distance grows with the stage count" );
    ZoneRules r2 = rk4Rules();
    r2.stencil_radius = 2;
    check( valid( { Zone{ 1, 19, 19, 109, 109 } }, wall, r2 ) && !valid( { Zone{ 1, 18, 19, 109, 109 } }, wall, r2 ), "and with the stencil radius" );
    ZoneRules mean = rk4Rules();
    mean.restriction = RestrictionKind::Mean;
    check( valid( good, wall, mean ), "the mean restriction is valid for the same zones" );
}

/**
 * @brief Pins the stage count the zone rules take from the scheme spec to the `k_max_` each iterator declares.
 * @note `MP` is the one exception: its tableau has two stages while the iterator declares `k_max_ = 3` (an oversized halo); the ring follows the stages.
 */
void testStageCounts() {
    const std::map<std::string, int> expected = {
        { "RK4", 4 },     { "RK3", 3 },       { "Heun2", 2 },    { "Heun3", 3 },      { "Ralston", 2 }, { "Ralston3", 3 }, { "Ralston4", 4 },
        { "Rule38", 4 },  { "SSPRK3", 3 },    { "MP", 2 },       { "HW", 3 },         { "Newton", 1 },  { "Nystroem", 6 }, { "BoSha", 4 },
        { "CashKarp", 6 }, { "DP45", 7 },     { "DP85", 12 },    { "Fehlberg2", 3 },  { "Fehlberg5", 6 }, { "NSRK78", 13 } };
    for ( const auto& [name, stages] : expected )
        check( PHOENIX::schemeSpec( name ).maxStage() == stages, "scheme " + name + ": maxStage() equals the iterator's k_max_ (" + std::to_string( stages ) + ")" );
}

/**
 * @brief Tests atlas packing and structural properties of the tables.
 */
void testPacking() {
    const GridSpec g = unitGrid( 128, true );
    HierarchyConfig c;
    c.grid = g;
    c.ring = 18;
    const std::vector<Zone> zones = { Zone{ 1, 20, 20, 52, 44 }, Zone{ 1, 70, 60, 90, 100 } };
    const PatchHierarchy h( c, zones );
    check( h.levels().size() == 2, "two levels" );
    const LevelAtlas& l1 = h.levels()[1];
    check( l1.blocks.size() == 2 && l1.blocks[0].oy == 0 && l1.blocks[0].w == 64 && l1.blocks[0].h == 48, "first block: core 64 x 48, at row 0" );
    check( l1.blocks[1].oy == 48 + 36 && l1.blocks[1].w == 40 && l1.blocks[1].h == 80, "second block is stacked along y after the first plus rings" );
    check( l1.width == 128 && l1.height == 224 && l1.width % kAtlasPad == 0 && l1.height % kAtlasPad == 0, "atlas dims are the extents rounded up to 32 (100 -> 128, 84+116=200 -> 224)" );
    check( l1.substeps == 4 && h.levels()[0].substeps == 1 && l1.nx == 256, "substeps 4^l, lattice N*2^l" );
    check( l1.blocks[0].gx0 == 40 && l1.blocks[1].gy0 == 120, "blocks remember their global core origin" );

    const long ring_cells0 = long( 64 + 36 ) * ( 48 + 36 ) - 64 * 48;
    const long ring_cells1 = long( 40 + 36 ) * ( 80 + 36 ) - 40 * 80;
    check( long( l1.interp_dst.size() ) == ring_cells0 + ring_cells1, "every ring cell outside every core is interpolated" );
    check( l1.copy_dst.empty() && l1.copy_src.size() == l1.copy_dst.size(), "disjoint zones need no copies" );
    check( l1.interp_src.size() == 16 * l1.interp_dst.size() && l1.interp_type.size() == l1.interp_dst.size(), "16 sources and one type per interpolation entry" );
    check( l1.restrict_dst.size() == size_t( 32 * 24 + 20 * 40 ) && l1.restrict_src.size() == 16 * l1.restrict_dst.size(), "one 4x4 restriction per covered parent cell" );
    const long used = long( 64 + 36 ) * ( 48 + 36 ) + long( 40 + 36 ) * ( 80 + 36 );
    check( long( l1.zero_dst.size() ) == long( l1.width ) * l1.height - used, "everything outside the blocks (and the padding) is zeroed" );

    const std::array<double, 16>* w = h.interpolationWeights().data();
    for ( int t = 0; t < 4; ++t ) {
        double s = 0;
        for ( double x : w[t] ) s += x;
        check( std::abs( s - 1.0 ) < 1e-14, "interpolation weights sum to one" );
    }
    double rs = 0;
    for ( double x : h.restrictionWeights() ) rs += x;
    check( std::abs( rs - 1.0 ) < 1e-14 && h.restrictionWeights().size() == 16 && h.restrictionOffsets().size() == 4, "o4 restriction: 4x4 taps, weights sum to one" );

    HierarchyConfig cm = c;
    cm.restriction = RestrictionKind::Mean;
    const PatchHierarchy hm( cm, zones );
    check( hm.restrictionOffsets().size() == 2 && hm.levels()[1].restrict_src.size() == 4 * hm.levels()[1].restrict_dst.size() && hm.restrictionWeights()[0] == 0.25,
           "mean restriction: 2x2 children, weight 1/4" );

    HierarchyConfig ch = c;
    ch.atlas_halo = 3;
    ch.base_halo = 2;
    const PatchHierarchy hh( ch, zones );
    const LevelAtlas& a0 = h.levels()[1];
    const LevelAtlas& a3 = hh.levels()[1];
    bool same = a0.interp_dst.size() == a3.interp_dst.size();
    for ( std::size_t i = 0; same && i < a0.interp_dst.size(); i += 37 ) {
        int x0, y0, x3, y3;
        a0.unflat( a0.interp_dst[i], x0, y0 );
        a3.unflat( a3.interp_dst[i], x3, y3 );
        same = x0 == x3 && y0 == y3 && a3.interp_dst[i] == ( y3 + 3 ) * ( a3.width + 6 ) + x3 + 3;
        int sx0, sy0, sx3, sy3;
        h.levels()[0].unflat( a0.interp_src[16 * i + 5], sx0, sy0 );
        hh.levels()[0].unflat( a3.interp_src[16 * i + 5], sx3, sy3 );
        same = same && sx0 == sx3 && sy0 == sy3 && a3.interp_src[16 * i + 5] == ( sy3 + 2 ) * ( 128 + 4 ) + sx3 + 2;
    }
    check( same, "flat index = (row + halo) * (width + 2 halo) + column + halo, for atlas and base" );

    const PatchHierarchy ov( c, { Zone{ 1, 20, 20, 52, 44 }, Zone{ 1, 40, 30, 70, 60 } } );
    const LevelAtlas& o1 = ov.levels()[1];
    check( !o1.copy_dst.empty() && o1.copy_dst.size() == o1.copy_src.size(), "overlapping zones copy from the owner" );
    int cx, cy, dx, dy;
    long from_first = 0;
    for ( std::size_t i = 0; i < o1.copy_dst.size(); ++i ) {
        o1.unflat( o1.copy_dst[i], dx, dy );
        o1.unflat( o1.copy_src[i], cx, cy );
        const AtlasBlock& b0 = o1.blocks[0];
        const AtlasBlock& b1 = o1.blocks[1];
        const bool dst_in_core1 = dx >= 18 && dx < 18 + b1.w && dy >= b1.oy + 18 && dy < b1.oy + 18 + b1.h;
        const bool src_in_core0 = cx >= 18 && cx < 18 + b0.w && cy >= b0.oy + 18 && cy < b0.oy + 18 + b0.h;
        if ( dst_in_core1 && src_in_core0 ) ++from_first;
    }
    check( from_first == 2 * 12 * 2 * 14, "the first zone owns the overlap: its 24 x 28 shared core cells are copied into the second block" );
    const std::string text = h.describe( 16.0 );
    check( text.find( "4 steps per base step" ) != std::string::npos && text.find( "MiB" ) != std::string::npos && text.find( "2 zone(s)" ) != std::string::npos,
           "describe lists zones, memory and substeps" );

    const PatchHierarchy deep( c, { Zone{ 1, 10, 10, 118, 118 }, Zone{ 2, 20, 20, 108, 108 }, Zone{ 3, 40, 40, 90, 90 } } );
    check( deep.levels().size() == 4 && deep.levels()[3].substeps == 64 && deep.describe( 8.0 ).find( "85 level steps" ) != std::string::npos,
           "x8 stack: 1 + 4 + 16 + 64 = 85 level steps per base step" );
}

/**
 * @brief One cell reference or weighted source in a fixture.
 */
struct Src {
    int x = 0;       ///< Atlas column.
    int y = 0;       ///< Atlas row.
    double w = 0;    ///< Weight.
    /**
     * @brief Orders by position then weight.
     * @param[in] o [const Src&] Other.
     * @return [bool] true when this sorts first.
     */
    bool operator<( const Src& o ) const { return x != o.x ? x < o.x : y != o.y ? y < o.y : w < o.w; }
};

/**
 * @brief Sorts sources by position and compares them with a tolerance on the weight.
 * @param[in] a [std::vector<Src>] First list.
 * @param[in] b [std::vector<Src>] Second list.
 * @return [bool] true when positions agree and weights agree within 1e-12.
 */
bool sameSources( std::vector<Src> a, std::vector<Src> b ) {
    if ( a.size() != b.size() ) return false;
    const auto byPos = []( const Src& p, const Src& q ) { return p.x != q.x ? p.x < q.x : p.y < q.y; };
    std::stable_sort( a.begin(), a.end(), byPos );
    std::stable_sort( b.begin(), b.end(), byPos );
    for ( std::size_t i = 0; i < a.size(); ++i )
        if ( a[i].x != b[i].x || a[i].y != b[i].y || std::abs( a[i].w - b[i].w ) > 1e-12 ) return false;
    return true;
}

/**
 * @brief One level of a fixture.
 */
struct FixtureLevel {
    int ax = 0, ay = 0;                                    ///< Reference atlas size.
    std::vector<std::array<int, 4>> blocks;                ///< `ox oy w h` per block.
    std::vector<std::array<int, 4>> copy;                  ///< `dx dy sx sy`.
    std::map<std::pair<int, int>, std::vector<Src>> interp;   ///< Destination to weighted sources.
    std::map<std::pair<int, int>, std::vector<Src>> restrict_; ///< Destination to weighted sources.
    std::vector<std::array<int, 2>> zero;                  ///< Unused cells.
};

/**
 * @brief One parsed fixture.
 */
struct Fixture {
    int n0 = 0, ring = 0;                  ///< Base cells and ring width.
    std::string restrict_kind;             ///< `mean` or `o4`.
    std::vector<Zone> zones;               ///< Zones in order.
    std::vector<double> interp_w, rest_w;  ///< Weights by source slot.
    std::vector<FixtureLevel> levels;      ///< Levels 1..max.
};

/**
 * @brief Reads a fixture written by export_tables.py.
 * @param[in] path [const std::filesystem::path&] File to read.
 * @param[out] f [Fixture&] Receives the content.
 * @return [bool] true when the file was read.
 */
bool readFixture( const std::filesystem::path& path, Fixture& f ) {
    std::ifstream in( path );
    if ( !in ) return false;
    std::string line;
    while ( std::getline( in, line ) ) {
        if ( line.empty() || line[0] == '#' ) continue;
        std::istringstream ls( line );
        std::string key;
        ls >> key;
        if ( key == "config" ) {
            ls >> f.n0 >> f.ring >> f.restrict_kind;
        } else if ( key == "zone" ) {
            Zone z;
            ls >> z.level >> z.x0 >> z.y0 >> z.x1 >> z.y1;
            f.zones.push_back( z );
        } else if ( key == "interp_w" ) {
            for ( double w; ls >> w; ) f.interp_w.push_back( w );
        } else if ( key == "rest_w" ) {
            for ( double w; ls >> w; ) f.rest_w.push_back( w );
        } else if ( key == "level" ) {
            int number = 0;
            f.levels.emplace_back();
            ls >> number >> f.levels.back().ax >> f.levels.back().ay;
        } else if ( key == "block" ) {
            std::array<int, 4> b{};
            ls >> b[0] >> b[1] >> b[2] >> b[3];
            f.levels.back().blocks.push_back( b );
        } else if ( key == "copy" || key == "interp" || key == "restrict" || key == "zero" ) {
            std::size_t n = 0, taps = 0;
            ls >> n;
            if ( key == "restrict" ) ls >> taps;
            FixtureLevel& lev = f.levels.back();
            for ( std::size_t i = 0; i < n; ++i ) {
                std::getline( in, line );
                std::istringstream rs( line );
                int dx, dy;
                rs >> dx >> dy;
                if ( key == "copy" ) {
                    int sx, sy;
                    rs >> sx >> sy;
                    lev.copy.push_back( { dx, dy, sx, sy } );
                } else if ( key == "zero" ) {
                    lev.zero.push_back( { dx, dy } );
                } else {
                    const std::vector<double>& w = key == "interp" ? f.interp_w : f.rest_w;
                    std::vector<Src> srcs;
                    for ( std::size_t k = 0; k < w.size(); ++k ) {
                        Src s;
                        rs >> s.x >> s.y;
                        s.w = w[k];
                        srcs.push_back( s );
                    }
                    ( key == "interp" ? lev.interp : lev.restrict_ )[{ dx, dy }] = srcs;
                }
            }
        }
    }
    return !f.levels.empty();
}

/**
 * @brief Compares the C++ hierarchy with one NumPy fixture, in atlas coordinates.
 * @param[in] path [const std::filesystem::path&] Fixture file.
 */
void compareFixture( const std::filesystem::path& path ) {
    const std::string name = path.stem().string();
    Fixture f;
    if ( !readFixture( path, f ) ) {
        check( false, name + ": fixture unreadable" );
        return;
    }
    HierarchyConfig c;
    c.grid = GridSpec{ f.n0, f.n0, double( f.n0 - 1 ), double( f.n0 - 1 ), true, true };
    c.ring = f.ring;
    c.restriction = f.restrict_kind == "mean" ? RestrictionKind::Mean : RestrictionKind::Order4;
    c.atlas_halo = 2;
    c.base_halo = 1;
    const PatchHierarchy h( c, f.zones );
    check( h.levels().size() == f.levels.size() + 1, name + ": level count" );
    for ( std::size_t l = 1; l < h.levels().size() && l <= f.levels.size(); ++l ) {
        const LevelAtlas& lev = h.levels()[l];
        const LevelAtlas& par = h.levels()[l - 1];
        const FixtureLevel& ref = f.levels[l - 1];
        const std::string tag = name + " level " + std::to_string( l );

        bool blocks = lev.blocks.size() == ref.blocks.size();
        for ( std::size_t b = 0; blocks && b < ref.blocks.size(); ++b )
            blocks = lev.blocks[b].ox == ref.blocks[b][0] && lev.blocks[b].oy == ref.blocks[b][1] && lev.blocks[b].w == ref.blocks[b][2] &&
                     lev.blocks[b].h == ref.blocks[b][3];
        check( blocks, tag + ": blocks (offset and core size)" );
        check( lev.width >= ref.ax && lev.height >= ref.ay && lev.width - ref.ax < kAtlasPad && lev.height - ref.ay < kAtlasPad,
               tag + ": atlas is the reference extent rounded up to 32" );

        std::vector<std::array<int, 4>> copies;
        for ( std::size_t i = 0; i < lev.copy_dst.size(); ++i ) {
            std::array<int, 4> e{};
            lev.unflat( lev.copy_dst[i], e[0], e[1] );
            lev.unflat( lev.copy_src[i], e[2], e[3] );
            copies.push_back( e );
        }
        std::vector<std::array<int, 4>> ref_copy = ref.copy;
        std::sort( copies.begin(), copies.end() );
        std::sort( ref_copy.begin(), ref_copy.end() );
        check( copies == ref_copy, tag + ": copy table (" + std::to_string( copies.size() ) + " vs " + std::to_string( ref_copy.size() ) + ")" );

        bool interp = lev.interp_dst.size() == ref.interp.size();
        for ( std::size_t i = 0; interp && i < lev.interp_dst.size(); ++i ) {
            int dx, dy;
            lev.unflat( lev.interp_dst[i], dx, dy );
            const auto it = ref.interp.find( { dx, dy } );
            if ( it == ref.interp.end() ) {
                interp = false;
                break;
            }
            std::vector<Src> mine;
            for ( int k = 0; k < 16; ++k ) {
                Src s;
                par.unflat( lev.interp_src[16 * i + std::size_t( k )], s.x, s.y );
                s.w = h.interpolationWeights()[lev.interp_type[i]][std::size_t( k )];
                mine.push_back( s );
            }
            interp = sameSources( mine, it->second );
        }
        check( interp, tag + ": interpolation table (" + std::to_string( lev.interp_dst.size() ) + " vs " + std::to_string( ref.interp.size() ) + " entries, sources and weights)" );

        const std::size_t taps = h.restrictionOffsets().size();
        bool restrict_ok = lev.restrict_dst.size() == ref.restrict_.size();
        for ( std::size_t i = 0; restrict_ok && i < lev.restrict_dst.size(); ++i ) {
            int dx, dy;
            par.unflat( lev.restrict_dst[i], dx, dy );
            const auto it = ref.restrict_.find( { dx, dy } );
            if ( it == ref.restrict_.end() ) {
                restrict_ok = false;
                break;
            }
            std::vector<Src> mine;
            for ( std::size_t k = 0; k < taps * taps; ++k ) {
                Src s;
                lev.unflat( lev.restrict_src[taps * taps * i + k], s.x, s.y );
                s.w = h.restrictionWeights()[k];
                mine.push_back( s );
            }
            restrict_ok = sameSources( mine, it->second );
        }
        check( restrict_ok, tag + ": restriction table (" + std::to_string( lev.restrict_dst.size() ) + " vs " + std::to_string( ref.restrict_.size() ) + " entries, sources and weights)" );

        std::vector<std::array<int, 2>> zeros, padding;
        for ( int32_t idx : lev.zero_dst ) {
            std::array<int, 2> e{};
            lev.unflat( idx, e[0], e[1] );
            ( e[0] < ref.ax && e[1] < ref.ay ? zeros : padding ).push_back( e );
        }
        std::vector<std::array<int, 2>> ref_zero = ref.zero;
        std::sort( zeros.begin(), zeros.end() );
        std::sort( ref_zero.begin(), ref_zero.end() );
        check( zeros == ref_zero, tag + ": zero table inside the reference extent" );
        check( padding.size() == std::size_t( lev.width ) * std::size_t( lev.height ) - std::size_t( ref.ax ) * std::size_t( ref.ay ),
               tag + ": the rest of the zero table is the padding" );
    }
}

/**
 * @brief Compares every NumPy fixture.
 */
void testNumpyTables() {
    const std::filesystem::path dir = PHOENIX_ZONE_FIXTURES;
    std::vector<std::filesystem::path> files;
    if ( std::filesystem::exists( dir ) )
        for ( const auto& e : std::filesystem::directory_iterator( dir ) )
            if ( e.path().extension() == ".txt" ) files.push_back( e.path() );
    std::sort( files.begin(), files.end() );
    check( files.size() >= 7, "NumPy fixtures found in " + dir.string() );
    for ( const auto& p : files ) compareFixture( p );
}

/**
 * @brief Path of the executable under test.
 * @return [std::filesystem::path] `PHOENIX_TEST_EXE` from the environment, else the build's executable.
 */
std::filesystem::path exePath() {
    if ( const char* env = std::getenv( "PHOENIX_TEST_EXE" ) ) return env;
    std::filesystem::path p = PHOENIX_TEST_EXE;
    if ( !std::filesystem::exists( p ) && std::filesystem::exists( p.string() + ".exe" ) ) p = p.string() + ".exe";
    return p;
}

/**
 * @brief Runs the executable with the runstring round-trip hook.
 * @param[in] runstring [const std::string&] Arguments.
 * @param[in] scratch [const std::filesystem::path&] Workspace and capture location.
 * @param[out] output [std::string&] Combined stdout and stderr.
 * @return [int] Exit status.
 */
int runExe( const std::string& runstring, const std::filesystem::path& scratch, std::string& output ) {
    const std::filesystem::path log = scratch / "run.log";
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --test-runstring-roundtrip --path \"" + scratch.string() + "/\" " + runstring +
                            " > \"" + log.string() + "\" 2>&1\"";
    const int code = std::system( cmd.c_str() );
    std::ifstream in( log, std::ios::binary );
    std::ostringstream ss;
    ss << in.rdbuf();
    output = ss.str();
    return code;
}

/**
 * @brief First `--zone` line of a captured output.
 * @param[in] output [const std::string&] Captured output.
 * @return [std::string] The line without its newline, empty when there is none.
 */
std::string zoneLine( const std::string& output ) {
    const std::size_t at = output.find( "--zone x" );
    return at == std::string::npos ? std::string() : output.substr( at, output.find( '\n', at ) - at );
}

/**
 * @brief Command-line checks through the executable: parse, resolve, validate, round trip.
 */
void testCommandLine() {
    if ( !std::filesystem::exists( exePath() ) ) {
        std::printf( "NOTICE: executable '%s' not found; command-line checks skipped\n", exePath().string().c_str() );
        return;
    }
    const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "phoenix_zone_test";
    std::filesystem::create_directories( scratch );
    const std::string grid = "--N 256 256 --L 100 100 ";
    std::string out;

    int code = runExe( grid + "--zone x2 cells 30 40 120 130", scratch, out );
    check( code == 0 && out.find( "round trip FAIL" ) == std::string::npos && out.find( "--zone x2 cells 30 40 120 130" ) != std::string::npos,
           "cells zone round-trips" );
    code = runExe( grid + "--zone x4 cells 80 80 160 160 --zone x2 cells 40 40 200 200", scratch, out );
    check( code == 0 && out.find( "--zone x4 cells 80 80 160 160" ) != std::string::npos &&
               out.find( "--zone x4 cells 80 80 160 160" ) < out.find( "--zone x2 cells 40 40 200 200" ),
           "several zones keep their order" );
    code = runExe( grid + "--zone x2 pos 0 0 width 20 20", scratch, out );
    check( code == 0 && out.find( "--zone x2 cells" ) != std::string::npos && out.find( "pos" ) == std::string::npos, "pos zone is written back as cells" );
    code = runExe( grid + "--zone x2 pos 0mum 0mum width 0.02mm 0.02mm", scratch, out );
    std::string same;
    runExe( grid + "--zone x2 pos 0 0 width 20 20", scratch, same );
    check( code == 0 && !zoneLine( out ).empty() && zoneLine( out ) == zoneLine( same ), "pos and width accept units like envelopes" );
    code = runExe( grid + "--envelope pulse 1 add width 5 5 pos 10 -10 --zone auto x4", scratch, out );
    check( code == 0 && out.find( "--zone x2 cells" ) != std::string::npos && out.find( "--zone x4 cells" ) != std::string::npos && out.find( "auto" ) == std::string::npos &&
               out.find( "round trip FAIL" ) == std::string::npos,
           "auto stacks are written back as cells" );
    code = runExe( grid + "--envelope pump 1 add width 5 5 --zone auto x2 --envelope pulse 1 add width 80 80", scratch, out );
    check( code == 0 && out.find( "--zone x2 cells" ) != std::string::npos, "auto skips the envelope wider than half the domain and keeps the other" );
    code = runExe( grid + "--zone auto x2", scratch, out );
    check( code == 0 && out.find( "--zone" ) == std::string::npos, "auto without envelopes creates no zone" );
    code = runExe( grid + "--zone x3 cells 1 2 3 4", scratch, out );
    check( code != 0 && out.find( "power of two" ) != std::string::npos, "bad factor is an error" );
    code = runExe( grid + "--zone x4 cells 50 50 100 100", scratch, out );
    check( code != 0 && out.find( "There is no x2 zone" ) != std::string::npos, "x4 without x2 is an error" );
    code = runExe( grid + "--zone x2 cells 5 50 100 100", scratch, out );
    check( code != 0 && out.find( "crosses the x-min (left) wall" ) != std::string::npos && out.find( "11 base cells" ) != std::string::npos,
           "a zone too close to the wall is an error that names the wall and the distance" );
    code = runExe( grid + "--zone x2 cells 5 6 251 100", scratch, out );
    check( code != 0 && out.find( "x-min (left), x-max (right), y-min (first row) walls" ) != std::string::npos,
           "the wall error names every violated wall" );
    code = runExe( grid + "--zone x2 cells 50 6 100 100", scratch, out );
    check( code != 0 && out.find( "crosses the y-min (first row) wall " ) != std::string::npos, "a single y wall is named as such" );
    code = runExe( grid + "--envelope pulse 1 add width 5 5 pos 10 -10 --zone auto x4 core 2 margin 1 max 60", scratch, out );
    check( code == 0 && out.find( "--zone x2 cells" ) != std::string::npos && out.find( "--zone x4 cells" ) != std::string::npos &&
               out.find( "auto" ) == std::string::npos && out.find( "round trip FAIL" ) == std::string::npos,
           "auto with options is written back as cells" );
    code = runExe( grid + "--zone auto x4 core -1", scratch, out );
    check( code != 0 && out.find( "core must be positive" ) != std::string::npos, "a bad auto option is an error" );
    code = runExe( grid + "--boundary periodic --zone x2 cells -5 50 100 100", scratch, out );
    check( code == 0 && out.find( "--zone x2 cells -5 50 100 100" ) != std::string::npos, "a periodic axis lets the zone wrap" );
    code = runExe( grid + "--solver ssfm --zone x2 cells 30 40 120 130", scratch, out );
    check( code != 0 && out.find( "SSFM" ) != std::string::npos, "SSFM with zones is an error" );
    code = runExe( grid + "--solver dp45 --zone x2 cells 14 40 120 130", scratch, out );
    check( code != 0 && out.find( "17 base cells" ) != std::string::npos, "the wall distance follows the scheme (7 stages need 17 cells)" );
    code = runExe( grid + "--solver dp45 --zone x2 cells 17 40 120 130", scratch, out );
    check( code == 0, "17 base cells are enough for DP45" );
    code = runExe( grid + "--solver rk4 hamilton 9cell4th --zone x2 cells 18 40 120 130", scratch, out );
    check( code != 0, "9cell4th doubles the ring (radius 2)" );
    code = runExe( grid + "--zone x2 cells 30 40 120", scratch, out );
    check( code != 0 && out.find( "four base-cell values" ) != std::string::npos, "short cells clause is an error" );

    std::filesystem::remove_all( scratch );
}

}

/**
 * @brief Runs every zone test and returns non-zero on any failed check.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
/**
 * @brief Compares AllowedRegion with validateZones() on a sweep of rectangles: a rectangle is allowed exactly when the library accepts the list.
 * @param[in] what [const std::string&] Description of the case.
 * @param[in] parents [const std::vector<Zone>&] Zones already placed (valid on their own).
 * @param[in] grid [const GridSpec&] Grid.
 * @param[in] level [int] Level of the swept zone.
 * @param[in] size [int] Side of the swept square in base cells.
 */
void expectRegionMatchesValidation( const std::string& what, const std::vector<Zone>& parents, const GridSpec& grid, int level, int size ) {
    const ZoneRules rules = rk4Rules();
    const AllowedRegion region( parents, grid, ringWidth( rules.k_max, rules.stencil_radius ), level );
    int mismatches = 0, accepted = 0;
    for ( int x0 = -2; x0 + size <= grid.nx + 2; ++x0 ) {
        for ( int y0 : { -1, grid.ny / 2 - size / 2, grid.ny / 3, grid.ny - size + 1 } ) {
            std::vector<Zone> list = parents;
            list.push_back( Zone{ level, x0, y0, x0 + size, y0 + size } );
            const bool lib = valid( list, grid, rules );
            const bool mine = region.allowsRect( x0, y0, x0 + size, y0 + size );
            accepted += lib ? 1 : 0;
            if ( lib != mine ) {
                ++mismatches;
                if ( mismatches <= 3 ) std::printf( "  %s: x0 %d y0 %d library %d region %d\n", what.c_str(), x0, y0, int( lib ), int( mine ) );
            }
        }
    }
    check( mismatches == 0, what + ": the allowed region agrees with validateZones() (" + std::to_string( mismatches ) + " mismatches)" );
    check( accepted > 0, what + ": the sweep contains accepted placements" );
}

/**
 * @brief Tests the zone text form, physical extents and the allowed-region helpers used by the GUI zone editor.
 */
void testZoneEdit() {
    const std::vector<Zone> zones = { Zone{ 1, 3, 4, 30, 40 }, Zone{ 3, -2, 0, 5, 7 } };
    check( formatZoneLines( zones ) == "x2 cells 3 4 30 40\nx8 cells -2 0 5 7", "formatZoneLines writes one clause body per line" );
    check( parseZoneLines( formatZoneLines( zones ) ) == zones, "zone text round trips" );
    check( parseZoneLines( "" ).empty() && formatZoneLines( {} ).empty(), "empty text is an empty list" );
    expectError( "pos is not staged", "cells", [] { parseZoneLines( "x2 pos 0 0 width 1 1" ); } );

    const GridSpec grid = unitGrid( 101, false );
    const ZoneExtent e = zoneExtent( grid, Zone{ 1, 40, 45, 60, 65 } );
    check( std::fabs( e.x - ( -50 - 0.5 + 50 ) ) < 1e-12 && std::fabs( e.w - 20 ) < 1e-12 && std::fabs( e.y - ( -50 - 0.5 + 55 ) ) < 1e-12, "zoneExtent centre and size" );
    check( zoneFromExtent( grid, 1, e ) == Zone{ 1, 40, 45, 60, 65 }, "zoneFromExtent inverts zoneExtent" );
    expectError( "extent size", "positive", [&] { zoneFromExtent( grid, 1, ZoneExtent{ 0, 0, 0, 5 } ); } );
    check( zoneBlockCells( Zone{ 2, 0, 0, 10, 20 }, 18 ) == ( 40 + 36 ) * ( 80 + 36 ), "zoneBlockCells counts core and ring" );

    const GridSpec g128 = unitGrid( 128, false );
    expectRegionMatchesValidation( "x2 on a walled grid", {}, g128, 1, 10 );
    expectRegionMatchesValidation( "x2 on a wide rectangle", {}, g128, 1, 30 );
    const std::vector<Zone> x2 = { Zone{ 1, 20, 20, 100, 100 } };
    expectRegionMatchesValidation( "x4 in one x2", x2, g128, 2, 8 );
    expectRegionMatchesValidation( "x4 in one x2, large", x2, g128, 2, 30 );
    const std::vector<Zone> touching = { Zone{ 1, 12, 20, 60, 100 }, Zone{ 1, 60, 20, 116, 100 } };
    expectRegionMatchesValidation( "x4 across two touching x2", touching, g128, 2, 12 );
    const std::vector<Zone> stack = { Zone{ 1, 12, 12, 116, 116 }, Zone{ 2, 30, 30, 98, 98 } };
    expectRegionMatchesValidation( "x8 in an x4 in an x2", stack, g128, 3, 6 );
    const GridSpec periodic = unitGrid( 96, true );
    expectRegionMatchesValidation( "x2 on a periodic grid", {}, periodic, 1, 12 );
    expectRegionMatchesValidation( "x4 in an x2 on a periodic grid", { Zone{ 1, 30, 30, 70, 70 } }, periodic, 2, 10 );
    check( AllowedRegion( {}, g128, 18, 2 ).empty(), "no x4 region without an x2 zone" );
    check( AllowedRegion( x2, g128, 18, 2 ).allows( 60, 60 ) && !AllowedRegion( x2, g128, 18, 2 ).allows( 22, 60 ), "cells near the parent edge are not allowed" );
    check( AllowedRegion( {}, g128, 18, 1 ).allows( 11, 11 ) && !AllowedRegion( {}, g128, 18, 1 ).allows( 10, 11 ), "level 1 keeps nestingDistance (11) cells from the wall" );

    const AllowedRegion region( {}, g128, 18, 1 );
    const Zone grown = region.fit( Zone{ 1, 60, 60, 61, 61 }, 0, 0, 128, 128 );
    check( grown == Zone{ 1, 11, 11, 117, 117 }, "fit grows an anchor cell to the largest allowed rectangle" );
    check( region.fit( grown, 40, 40, 70, 70 ) == Zone{ 1, 40, 40, 70, 70 }, "fit shrinks freely" );
    check( region.fit( Zone{ 1, 20, 20, 40, 40 }, 5, 5, 100, 100 ) == Zone{ 1, 11, 11, 100, 100 }, "fit stops each edge at the region" );
    check( region.shift( Zone{ 1, 20, 20, 40, 40 }, -30, 5 ) == Zone{ 1, 11, 25, 31, 45 }, "shift slides along the region edge" );
    check( region.shift( Zone{ 1, 20, 20, 40, 40 }, 10, -50 ) == Zone{ 1, 30, 11, 50, 31 }, "shift clamps each axis on its own" );
    int fx = 0, fy = 0;
    check( region.nearestCell( 0, 0, fx, fy ) && fx == 11 && fy == 11, "nearestCell finds the allowed cell closest to a position" );
    check( !AllowedRegion( {}, g128, 18, 2 ).nearestCell( 5, 5, fx, fy ), "nearestCell reports an empty region" );

    try {
        validateZones( { Zone{ 1, 20, 20, 40, 40 }, Zone{ 2, 20, 20, 30, 30 } }, g128, rk4Rules() );
        check( false, "an x4 zone at the edge of its parent is rejected" );
    } catch ( const ZoneError& err ) {
        check( err.zone == 1, "ZoneError names the offending zone (nesting)" );
    }
    try {
        validateZones( { Zone{ 1, 5, 20, 40, 40 } }, g128, rk4Rules() );
        check( false, "a zone in the wall distance is rejected" );
    } catch ( const ZoneError& err ) {
        check( err.zone == 0, "ZoneError names the offending zone (wall)" );
    }
    try {
        validateZones( { Zone{ 1, 20, 20, 40, 40 }, Zone{ 1, 50, 50, 50, 60 } }, g128, rk4Rules() );
        check( false, "an empty zone is rejected" );
    } catch ( const ZoneError& err ) {
        check( err.zone == 1, "ZoneError names the offending zone (empty)" );
    }
    try {
        validateZones( { Zone{ 3, 20, 20, 40, 40 } }, g128, rk4Rules() );
        check( false, "an x8 zone without parents is rejected" );
    } catch ( const ZoneError& err ) {
        check( err.zone == 0, "ZoneError names a zone for a missing parent level" );
    }
}

/**
 * @brief Tests moving a zone with the zones inside it, the rejection of impossible moves, and the core transfer between two zone sets.
 */
void testMoveZone() {
    const GridSpec wall = unitGrid( 200, false );
    const std::vector<Zone> stack = { Zone{ 1, 40, 40, 140, 140 }, Zone{ 2, 60, 60, 100, 100 }, Zone{ 1, 150, 40, 185, 90 }, Zone{ 3, 70, 70, 90, 90 } };
    check( zoneContains( stack[0], stack[1], wall ) && !zoneContains( stack[1], stack[0], wall ) && !zoneContains( stack[0], stack[2], wall ), "zoneContains is containment of the rectangles" );

    const std::vector<Zone> moved = moveZone( stack, 0, 5, -3, wall, rk4Rules() );
    check( moved.size() == 4 && moved[0] == Zone{ 1, 45, 37, 145, 137 } && moved[1] == Zone{ 2, 65, 57, 105, 97 }, "the zone and the x4 zone inside it move by the same offset" );
    check( moved[3] == Zone{ 3, 75, 67, 95, 87 } && moved[2] == stack[2], "the x8 zone inside the moved x4 zone moves too; an unrelated zone stays" );
    check( moveZone( stack, 1, 4, 4, wall, rk4Rules() )[3] == Zone{ 3, 74, 74, 94, 94 } && moveZone( stack, 1, 4, 4, wall, rk4Rules() )[0] == stack[0], "moving the x4 zone takes its x8 child and leaves its parent" );
    check( moveZone( stack, 0, 0, 0, wall, rk4Rules() ) == stack, "a zero displacement returns the list" );
    check( moveZone( stack, 3, -6, 2, wall, rk4Rules() )[3] == Zone{ 3, 64, 72, 84, 92 }, "a zone without children moves alone" );

    expectError( "no such zone", "no zone 7", [&] { moveZone( stack, 7, 1, 0, wall, rk4Rules() ); } );
    expectError( "into the wall", "Cannot move zone", [&] { moveZone( stack, 2, 20, 0, wall, rk4Rules() ); } );
    expectError( "child leaves its parent", "Nesting violated", [&] { moveZone( stack, 1, 45, 0, wall, rk4Rules() ); } );
    try {
        moveZone( stack, 1, 45, 0, wall, rk4Rules() );
    } catch ( const ZoneError& e ) {
        check( e.zone == 1, "a rejected move names the offending zone of the moved list" );
    }
    const std::vector<Zone> seam = { Zone{ 1, 40, 40, 110, 140 }, Zone{ 2, 60, 60, 150, 100 }, Zone{ 1, 100, 40, 170, 140 } };
    expectError( "parent away from a child it does not contain", "Nesting violated", [&] { moveZone( seam, 0, 0, 30, wall, rk4Rules() ); } );
    check( moveZone( seam, 2, 10, 0, wall, rk4Rules() )[1] == seam[1], "a parent that only overlaps a child does not carry it" );

    const GridSpec per = unitGrid( 96, true );
    const std::vector<Zone> wrapping = { Zone{ 1, 80, 10, 110, 40 }, Zone{ 2, 90, 20, 100, 30 } };
    check( moveZone( wrapping, 0, 20, 0, per, rk4Rules() )[0] == Zone{ 1, 4, 10, 34, 40 } && moveZone( wrapping, 0, 20, 0, per, rk4Rules() )[1] == Zone{ 2, 14, 20, 24, 30 },
           "on a periodic axis a moved range is normalized to start inside the domain, children with it" );
    check( moveZone( wrapping, 0, -100, 0, per, rk4Rules() )[1] == Zone{ 2, 86, 20, 96, 30 }, "a displacement larger than the period wraps" );
    check( zoneContains( Zone{ 1, 90, 0, 110, 10 }, Zone{ 2, 2, 0, 8, 5 }, per ), "containment is modulo the period on a periodic axis" );
    check( snapToBaseCells( unitGrid( 101, false ), 0, 3.4 ) == 3 && snapToBaseCells( unitGrid( 101, false ), 1, -3.6 ) == -4, "a drag is rounded to whole base cells" );

    const GridSpec g = unitGrid( 160, false );
    HierarchyConfig c;
    c.grid = g;
    c.ring = 18;
    const std::vector<Zone> before = { Zone{ 1, 40, 40, 100, 100 }, Zone{ 2, 55, 55, 85, 85 } };
    const std::vector<Zone> after = moveZone( before, 0, 6, 0, g, rk4Rules() );
    const PatchHierarchy old_h( c, before ), new_h( c, after );
    for ( int level = 1; level <= 2; ++level ) {
        const CoreTransfer t = new_h.coreTransfer( level, &old_h );
        const InterpolationTable all = new_h.coreInterpolation( level );
        std::vector<int32_t> joined = t.interpolate.dst;
        joined.insert( joined.end(), t.copy_dst.begin(), t.copy_dst.end() );
        std::vector<int32_t> expected = all.dst;
        std::sort( joined.begin(), joined.end() );
        std::sort( expected.begin(), expected.end() );
        check( joined == expected, "retained and interpolated core cells together are the owner core cells of the level (level " + std::to_string( level ) + ")" );
        const long kept = level == 1 ? 108L * 120 : 96L * 120, fresh_cells = level == 1 ? 12L * 120 : 24L * 120;
        check( long( t.copy_dst.size() ) == kept && t.copy_dst.size() == t.copy_src.size(), "a translation keeps the overlap of the old and new core (level " + std::to_string( level ) + ")" );
        check( long( t.interpolate.dst.size() ) == fresh_cells, "and interpolates only the uncovered strip (level " + std::to_string( level ) + ")" );
    }
    const CoreTransfer shifted = new_h.coreTransfer( 1, &old_h );
    bool same_cell = true;
    const LevelAtlas& nl = new_h.levels()[1];
    const LevelAtlas& ol = old_h.levels()[1];
    for ( std::size_t i = 0; i < shifted.copy_dst.size(); ++i ) {
        int nx = 0, ny = 0, ox = 0, oy = 0;
        nl.unflat( shifted.copy_dst[i], nx, ny );
        ol.unflat( shifted.copy_src[i], ox, oy );
        const std::size_t a = std::size_t( ny ) * std::size_t( nl.width ) + std::size_t( nx ), b = std::size_t( oy ) * std::size_t( ol.width ) + std::size_t( ox );
        same_cell = same_cell && nl.cell_gx[a] == ol.cell_gx[b] && nl.cell_gy[a] == ol.cell_gy[b];
    }
    check( same_cell, "every kept cell is copied from the cell with the same global index" );

    const std::vector<Zone> grown = { Zone{ 1, 36, 40, 106, 100 }, Zone{ 2, 55, 55, 85, 85 } };
    const PatchHierarchy grown_h( c, grown );
    const CoreTransfer partial = grown_h.coreTransfer( 1, &old_h );
    check( long( partial.interpolate.dst.size() ) == 20L * 120 && long( partial.copy_dst.size() ) == 120L * 120, "a grown zone interpolates only the new strips (20 x 120 cells) and keeps the rest" );
    check( grown_h.coreTransfer( 2, &old_h ).interpolate.dst.empty(), "an unchanged level interpolates nothing" );
    const CoreTransfer fresh = new_h.coreTransfer( 1, nullptr );
    check( fresh.copy_dst.empty() && fresh.interpolate.dst.size() == new_h.coreInterpolation( 1 ).dst.size(), "without a previous hierarchy everything is interpolated" );
    const PatchHierarchy one_level( c, { Zone{ 1, 40, 40, 100, 100 } } );
    check( new_h.coreTransfer( 2, &one_level ).copy_dst.empty() && !new_h.coreTransfer( 2, &one_level ).interpolate.dst.empty(), "a level the previous hierarchy lacks is interpolated entirely" );
    HierarchyConfig other = c;
    other.ring = 26;
    bool refused = false;
    const PatchHierarchy wider( other, { Zone{ 1, 40, 40, 100, 100 } } );
    try {
        new_h.coreTransfer( 1, &wider );
    } catch ( const std::invalid_argument& ) {
        refused = true;
    }
    check( refused, "a previous hierarchy with another ring is refused" );
}

/**
 * @brief Tests mergeContainedZones(): contained and equal zones are absorbed, everything else is untouched, the order is kept, and moveZone() merges.
 */
void testMergeContained() {
    const GridSpec wall = unitGrid( 200, false );
    const GridSpec ring = unitGrid( 64, true );
    using List = std::vector<Zone>;

    const List inside = { Zone{ 1, 40, 40, 140, 140 }, Zone{ 1, 60, 60, 100, 100 }, Zone{ 1, 150, 40, 185, 90 } };
    check( mergeContainedZones( inside, wall ) == List{ inside[0], inside[2] }, "an x2 inside an x2 is absorbed, the others keep their order" );
    const List outer_last = { Zone{ 1, 60, 60, 100, 100 }, Zone{ 1, 150, 40, 185, 90 }, Zone{ 1, 40, 40, 140, 140 } };
    check( mergeContainedZones( outer_last, wall ) == List{ outer_last[1], outer_last[2] }, "the absorbed zone goes whichever side of its container it stands" );
    check( mergeContainedZones( { Zone{ 1, 40, 40, 140, 140 }, Zone{ 1, 40, 40, 140, 140 }, Zone{ 1, 40, 40, 140, 140 } }, wall ) == List{ Zone{ 1, 40, 40, 140, 140 } },
           "equal duplicates keep one" );
    check( mergeContainedZones( { Zone{ 1, 40, 40, 140, 140 }, Zone{ 1, 60, 60, 100, 100 }, Zone{ 1, 62, 62, 80, 80 } }, wall ) == List{ Zone{ 1, 40, 40, 140, 140 } },
           "a chain of contained zones collapses into the outermost" );

    const List partial = { Zone{ 1, 40, 40, 100, 100 }, Zone{ 1, 80, 80, 140, 140 } };
    check( mergeContainedZones( partial, wall ) == partial, "partial overlap is untouched" );
    const List edge = { Zone{ 1, 40, 40, 140, 140 }, Zone{ 1, 40, 40, 141, 100 } };
    check( mergeContainedZones( edge, wall ) == edge, "a zone sticking out by one cell is not contained" );
    const List levels = { Zone{ 1, 40, 40, 140, 140 }, Zone{ 2, 60, 60, 100, 100 }, Zone{ 3, 70, 70, 90, 90 } };
    check( mergeContainedZones( levels, wall ) == levels, "zones of other levels inside a zone stay (finer children kept)" );
    check( mergeContainedZones( {}, wall ).empty(), "an empty list stays empty" );
    const List broken = { Zone{ 1, 40, 40, 140, 140 }, Zone{ 1, 60, 60, 60, 100 } };
    check( mergeContainedZones( broken, wall ) == broken, "an empty zone is left for validateZones() to reject" );

    const List crossing = { Zone{ 1, 56, 10, 64, 30 }, Zone{ 1, 60, 12, 68, 20 } };
    check( mergeContainedZones( crossing, ring ) == crossing, "periodic: a zone that only partly overlaps is not absorbed" );
    check( mergeContainedZones( { Zone{ 1, 56, 10, 72, 30 }, Zone{ 1, 0, 12, 4, 20 }, Zone{ 1, 60, 12, 68, 20 } }, ring ) == List{ Zone{ 1, 56, 10, 72, 30 } },
           "periodic: containment is modulo the period (cells 0..4 are cells 64..68)" );

    const GridSpec big = unitGrid( 200, false );
    const List stack = { Zone{ 1, 40, 40, 100, 100 }, Zone{ 1, 110, 40, 140, 100 }, Zone{ 2, 60, 60, 80, 80 } };
    const List slid  = moveZone( stack, 1, -40, 0, big, rk4Rules() );
    check( slid.size() == 2 && slid[0] == stack[0] && slid[1] == stack[2], "moveZone: a zone moved into a zone of its level is absorbed; the finer child stays" );
}

int main() {
    testParse();
    testCoordinates();
    testResolve();
    testValidation();
    testStageCounts();
    testPacking();
    testNumpyTables();
    testCommandLine();
    testZoneEdit();
    testMoveZone();
    testMergeContained();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
