/**
 * @file property_spec_test.cpp
 * @brief Pins that the Properties spec covers every GUI-editable registry key exactly once, for every built-in system.
 */

#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "gui/core/property_spec.hpp"
#include "gui/core/saved_defaults.hpp"
#include "system/definition/active_system.hpp"
#include "system/parameter_registry.hpp"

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
 * @brief Pins `--zone` as a restart-only, non-structural key: the launch composer drops every base line of a structural key and re-emits
 * it from the staged map, which has no zone seed, so a structural `--zone` was silently lost when a run was started from the Setup.
 */
static void testZoneSurvivesLaunch() {
    std::printf( "-- unit: --zone survives the launch composition --\n" );
    System::selectActiveSystem( "gpscalar" );
    const ParameterDescriptor* zone = ParameterRegistry::findParameter( "--zone" );
    CHECK( zone != nullptr, "--zone exists in the registry" );
    CHECK( zone && !zone->structural, "--zone is not structural (its lines pass through composeLaunchRunstring)" );
    CHECK( zone && zone->requires_restart, "--zone still needs a restart" );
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
    testZoneSurvivesLaunch();
    testSystemGroups();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
