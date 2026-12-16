/**
 * @file property_spec_test.cpp
 * @brief Pins that the Properties spec covers every GUI-editable registry key exactly once, for every built-in system.
 */

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gui/core/launch_runstring.hpp"
#include "gui/core/property_spec.hpp"
#include "gui/core/saved_defaults.hpp"
#include "gui/core/zone_staging.hpp"
#include "system/definition/active_system.hpp"
#include "system/parameter_registry.hpp"
#include "system/zone_edit.hpp"

using namespace PHOENIX;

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
 * @brief Prints the keys of one audit list under a heading.
 * @param[in] heading [const char*] What the keys are.
 * @param[in] keys [const std::vector<std::string>&] The keys.
 */
static void report( const char* heading, const std::vector<std::string>& keys ) {
    for ( const std::string& k : keys ) std::printf( "  %s: %s\n", heading, k.c_str() );
}

/**
 * @brief Audits the spec against the registry of one system.
 * @param[in] system [const char*] Built-in system name to activate.
 */
static void testSystem( const char* system ) {
    std::printf( "-- unit: spec coverage with system %s --\n", system );
    System::selectActiveSystem( system );
    const auto& registry = ParameterRegistry::all();

    const Gui::SpecAudit audit = Gui::auditPropertySpec( registry );
    report( "missing", audit.missing );
    report( "duplicated", audit.duplicated );
    report( "unknown", audit.unknown );
    CHECK( audit.missing.empty(), "every GUI-editable key has a row or a hidden entry" );
    CHECK( audit.duplicated.empty(), "no key is covered twice" );
    CHECK( audit.unknown.empty(), "every key the spec names exists in the registry" );

    int editable = 0;
    for ( const auto& d : registry )
        if ( Gui::isGuiEditable( d ) ) ++editable;
    CHECK( editable > 20, "the audit sees a realistic number of editable keys" );
}

/**
 * @brief Pins `--zone` as a staged, restart-only key: it is structural (the launch composer re-emits it from the staged map, which is seeded from the
 * run's zones) and the Zone section of the Grid tab is its only row, so it is no longer hidden.
 */
static void testZoneIsStaged() {
    std::printf( "-- unit: --zone is staged and edited in the Grid tab --\n" );
    System::selectActiveSystem( "gpscalar" );
    const ParameterDescriptor* zone = ParameterRegistry::findParameter( "--zone" );
    CHECK( zone != nullptr, "--zone exists in the registry" );
    CHECK( zone && zone->structural, "--zone is structural (staged as text, merged by composeLaunchRunstring)" );
    CHECK( zone && zone->requires_restart, "--zone still needs a restart" );
    CHECK( zone && zone->default_fn, "--zone has a staging seed" );
    CHECK( zone && Gui::isGuiEditable( *zone ), "--zone is GUI-editable, so the audit demands a row for it" );
    for ( const Gui::HiddenKey& h : Gui::hiddenKeys() ) CHECK( std::string( h.key ) != "--zone", "--zone is not a hidden key any more" );

    bool in_grid_zones = false;
    if ( const Gui::SpecTab* grid = Gui::propertySpecFor( Gui::RailTab::Grid ) )
        for ( const Gui::SpecSection& s : grid->sections )
            for ( const Gui::SpecSub& sub : s.subs )
                for ( const Gui::SpecRow& r : sub.rows )
                    for ( const char* k : r.covers )
                        if ( std::string( k ) == "--zone" && r.custom == Gui::CustomRow::Zones ) in_grid_zones = true;
    CHECK( in_grid_zones, "the Grid tab's Refinement zones row covers --zone" );

    bool substeps_row = false;
    if ( const Gui::SpecTab* solver = Gui::propertySpecFor( Gui::RailTab::TimeSolver ) )
        for ( const Gui::SpecSection& s : solver->sections )
            for ( const Gui::SpecSub& sub : s.subs )
                for ( const Gui::SpecRow& r : sub.rows )
                    if ( r.custom == Gui::CustomRow::ZoneSubsteps ) substeps_row = std::string( s.title ) == "Solver";
    CHECK( substeps_row, "Time & solver > Solver shows the substeps per base step" );
}

/**
 * @brief Pins that the launch composition keeps every staged `--zone` as its own line and that a staged edit replaces the configured zones.
 * This is the path a launch from the Setup (a GUI started without -start) takes; the base lines of the structural key are dropped, so a staged value that
 * lost a zone would lose it from the run.
 */
static void testZonesSurviveCompose() {
    std::printf( "-- unit: staged --zone lines are composed one per zone --\n" );
    const std::string base = "--N 128 128\n--zone x2 cells 1 1 2 2\n--time 1\n";
    const std::string two  = Zones::formatZoneLines( Zones::parseZoneLines( "x2 cells 20 20 100 100\nx4 cells 40 40 80 80" ) );

    std::map<std::string, std::string> staged;
    staged["--zone"] = two;
    const std::string out = Gui::composeLaunchRunstringFromBase( base, staged );
    std::printf( "%s", out.c_str() );
    CHECK( out.find( "--zone x2 cells 20 20 100 100\n" ) != std::string::npos, "first staged zone is emitted" );
    CHECK( out.find( "--zone x4 cells 40 40 80 80\n" ) != std::string::npos, "second staged zone is emitted" );
    CHECK( out.find( "cells 1 1 2 2" ) == std::string::npos, "the configured zone line is replaced, not duplicated" );
    CHECK( out.find( "--time 1" ) != std::string::npos, "non-structural base lines survive" );
    size_t zones = 0;
    for ( size_t at = out.find( "--zone" ); at != std::string::npos; at = out.find( "--zone", at + 1 ) ) ++zones;
    CHECK( zones == 2, "exactly one --zone line per zone" );

    staged["--zone"] = Zones::formatZoneLines( Zones::parseZoneLines( "x2 cells 30 30 90 90" ) );
    const std::string edited = Gui::composeLaunchRunstringFromBase( base, staged );
    CHECK( edited.find( "--zone x2 cells 30 30 90 90\n" ) != std::string::npos && edited.find( "20 20 100 100" ) == std::string::npos,
           "a staged edit is what gets emitted" );

    staged["--zone"].clear();
    CHECK( Gui::composeLaunchRunstringFromBase( base, staged ).find( "--zone" ) == std::string::npos, "an empty staged list removes the zones" );
}

/**
 * @brief Pins the shared "zone editing unavailable" predicate: only a staged system other than the active one (and no project import) drops the zones.
 */
static void testZoneEditingUnavailableOnSwitch() {
    std::printf( "-- unit: zone editing is unavailable while a system switch is staged --\n" );
    Gui::SetupModel model;
    CHECK( !model.systemSwitchStaged( "gpscalar" ), "an empty selection stages no switch" );
    model.selected_system = "gpscalar";
    CHECK( !model.systemSwitchStaged( "gpscalar" ), "the active system selected again stages no switch" );
    model.selected_system = "gptetm";
    CHECK( model.systemSwitchStaged( "gpscalar" ), "a different system stages a switch" );
    model.import_staged = true;
    CHECK( !model.systemSwitchStaged( "gpscalar" ), "a staged project import is not a switch" );
    CHECK( std::string( Gui::kZonesDroppedOnSwitch ).find( "dropped" ) != std::string::npos, "the shared reason names the dropped zones" );
}

/**
 * @brief Pins that the Zone tool's selection follows its zone when the staged list is edited elsewhere, and is cleared when the zone is gone.
 */
static void testZoneSelectionFollowsList() {
    std::printf( "-- unit: zone selection follows the zone through list edits --\n" );
    const Zones::Zone a{ 1, 10, 10, 50, 50 }, b{ 1, 60, 10, 90, 50 }, c{ 2, 20, 20, 40, 40 };
    CHECK( Gui::resolveZoneSelection( { a, b, c }, -1, b ) == -1, "no selection stays none" );
    CHECK( Gui::resolveZoneSelection( { a, b, c }, 1, b ) == 1, "an unchanged list keeps the index" );
    CHECK( Gui::resolveZoneSelection( { b, c }, 1, b ) == 0, "deleting an earlier zone moves the index down with the zone" );
    CHECK( Gui::resolveZoneSelection( { c, a, b }, 1, b ) == 2, "reordering moves the index with the zone" );
    CHECK( Gui::resolveZoneSelection( { a, c }, 1, b ) == -1, "deleting the selected zone clears the selection" );
    CHECK( Gui::resolveZoneSelection( {}, 0, b ) == -1, "an empty list clears the selection" );
}

/**
 * @brief Pins the hidden list: each entry is a registry key and not also a row.
 */
static void testHiddenKeys() {
    std::printf( "-- unit: hidden keys --\n" );
    System::selectActiveSystem( "gpscalar" );
    for ( const Gui::HiddenKey& h : Gui::hiddenKeys() ) {
        CHECK( ParameterRegistry::findParameter( h.key ) != nullptr, "hidden key exists in the registry" );
        CHECK( h.reason && h.reason[0], "hidden key states where it is edited" );
        CHECK( !Gui::specNamesKey( h.key ), "hidden key is not also a row" );
    }
}

/**
 * @brief The revert baseline covers launch-only parameters and reports a change only after the value moved.
 */
static void testSavedDefaults() {
    std::printf( "-- unit: saved defaults --\n" );
    ParameterDescriptor launch_only{};
    launch_only.display_name     = "Launch-only value";
    launch_only.requires_restart = true;
    launch_only.runtime_updatable = false;

    Gui::SavedDefaults saved;
    CHECK( saved.empty(), "a new baseline is empty" );
    CHECK( !saved.differsFrom( launch_only, ParamValue( 1.0 ) ), "an uncaptured parameter never reports a change" );

    saved.store( launch_only, ParamValue( 1.0 ) );
    CHECK( !saved.empty(), "storing fills the baseline" );
    CHECK( saved.find( launch_only ) != nullptr, "a launch-only parameter is part of the baseline" );
    CHECK( !saved.differsFrom( launch_only, ParamValue( 1.0 ) ), "the saved value is not a change" );
    CHECK( saved.differsFrom( launch_only, ParamValue( 2.0 ) ), "a moved value is a change" );

    saved.store( launch_only, ParamValue( 2.0 ) );
    CHECK( !saved.differsFrom( launch_only, ParamValue( 2.0 ) ), "storing again replaces the saved value" );

    ParameterDescriptor unnamed{};
    saved.store( unnamed, ParamValue( 5.0 ) );
    CHECK( saved.find( unnamed ) == nullptr, "a descriptor without a name is ignored" );
}

/**
 * @brief Pins the system parameter grouping and that every group has a row in the spec.
 */
static void testSystemGroups() {
    std::printf( "-- unit: system parameter groups --\n" );
    CHECK( Gui::systemParamGroup( "ps^-1" ) == Gui::SystemParamGroup::Rates, "per-time unit is a rate" );
    CHECK( Gui::systemParamGroup( "eV*mum^2" ) == Gui::SystemParamGroup::Interactions, "energy-area unit is an interaction" );
    CHECK( Gui::systemParamGroup( "ps^-1*mum^2" ) == Gui::SystemParamGroup::Interactions, "rate-area unit is an interaction" );
    CHECK( Gui::systemParamGroup( "" ) == Gui::SystemParamGroup::Masses, "unit-less is a constant" );

    const Gui::SpecTab* system = Gui::propertySpecFor( Gui::RailTab::System );
    CHECK( system != nullptr, "System tab has a spec" );
    std::set<int> groups;
    if ( system )
        for ( const auto& s : system->sections )
            for ( const auto& sub : s.subs )
                for ( const auto& r : sub.rows )
                    if ( r.custom == Gui::CustomRow::SystemParams ) groups.insert( r.arg );
    CHECK( (int)groups.size() == Gui::kSystemParamGroupCount, "every system parameter group has exactly one row" );
}

int main() {
    testSavedDefaults();
    testSystem( "gpscalar" );
    testSystem( "gptetm" );
    testSystem( "nlse2d" );
    testHiddenKeys();
    testZoneIsStaged();
    testZonesSurviveCompose();
    testZoneEditingUnavailableOnSwitch();
    testZoneSelectionFollowsList();
    testSystemGroups();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
