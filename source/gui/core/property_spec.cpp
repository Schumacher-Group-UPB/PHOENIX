/**
 * @file property_spec.cpp
 * @brief The declarative Properties layout and its audit against the parameter registry.
 */

#ifdef SFML_RENDER

#include "gui/core/property_spec.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>

namespace PHOENIX::Gui {

namespace {

/**
 * @brief A row for one registry parameter.
 * @param[in] key [const char*] Registry key.
 * @param[in] when [RowWhen] When the row is offered.
 * @return [SpecRow] The row.
 */
SpecRow param( const char* key, RowWhen when = RowWhen::Always ) {
    SpecRow r;
    r.key  = key;
    r.when = when;
    return r;
}

/**
 * @brief A row for a registry key declared by the active system, with a placeholder for systems that lack it.
 * @param[in] key [const char*] System parameter name.
 * @param[in] label [const char*] Label shown while the active system lacks the key.
 * @param[in] unit [const char*] Unit shown while the active system lacks the key.
 * @param[in] optional [bool] Skip the row silently when the key is absent.
 * @return [SpecRow] The row.
 */
SpecRow systemParam( const char* key, const char* label, const char* unit, bool optional ) {
    SpecRow r;
    r.key      = key;
    r.label    = label;
    r.unit     = unit;
    r.optional = optional;
    return r;
}

/**
 * @brief A custom row.
 * @param[in] custom [CustomRow] Widget to draw.
 * @param[in] label [const char*] Label the filter matches.
 * @param[in] covers [std::vector<const char*>] Registry keys the widget edits.
 * @param[in] when [RowWhen] When the row is offered.
 * @param[in] arg [int] Widget argument.
 * @return [SpecRow] The row.
 */
SpecRow custom( CustomRow custom, const char* label, std::vector<const char*> covers = {}, RowWhen when = RowWhen::Always, int arg = 0 ) {
    SpecRow r;
    r.custom = custom;
    r.label  = label;
    r.covers = std::move( covers );
    r.when   = when;
    r.arg    = arg;
    return r;
}

/**
 * @brief Marks a custom row as the second appearance of a widget drawn in another section.
 * @param[in] row [SpecRow] Row to mark.
 * @return [SpecRow] The row, excluded from coverage.
 */
SpecRow mirrored( SpecRow row ) {
    row.covers.clear();
    row.mirror = true;
    return row;
}

const std::vector<const char*> kChannelKeys = {
    "--outputCadence", "--outputCadenceUnit", "--outputExact",
    "--outputCadenceGui", "--outputCadencePoints", "--outputCadenceCuts", "--outputCadenceStats",
    "--outputCadenceHistory", "--outputCadenceSeries", "--outputCadenceStability", "--outputCadenceSnapshot",
    "--outputAtGui", "--outputAtPoints", "--outputAtCuts", "--outputAtStats",
    "--outputAtHistory", "--outputAtSeries", "--outputAtStability", "--outputAtSnapshot",
};

const std::vector<const char*> kFftKeys = { "--fftEnabled", "--fftCadence", "--fftCadenceUnit", "--fftOnce" };

/**
 * @brief Builds the spec once.
 * @return [std::vector<SpecTab>] The registry-driven rail tabs.
 */
std::vector<SpecTab> buildSpec() {
    using C = CustomRow;
    std::vector<SpecTab> spec;

    spec.push_back( { RailTab::Run, {
        { "##sec_launch", Icon::kLaunch, "Launch", true, nullptr, nullptr, RowWhen::SetupOnly, {
            { nullptr, nullptr, nullptr, {
                custom( C::RunFinished, "Previous run finished" ),
                custom( C::LaunchBar, "Validate" ),
                custom( C::StartPaused, "Start paused" ),
                custom( C::LaunchPreview, "Launches preview warnings" ),
            } } } },
        { "##sec_edits", Icon::kParameters, "Parameter edits", true, nullptr, nullptr, RowWhen::RunningOnly, {
            { nullptr, nullptr, nullptr, { custom( C::ParamMode, "Edit mode live staged" ) } } } },
        { "##sec_state", Icon::kProgress, "State & progress", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::StateProgress, "Progress time state dt" ) } } } },
        { "##sec_speed", Icon::kSpeed, "Speed", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::Speed, "Speed limit current" ) } } } },
        { "##sec_stats", Icon::kStatistics, "Statistics", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::Statistics, "Statistics iterations step cost rate ETA" ) } } } },
        { "##sec_processing", Icon::kOutput, "Processing", false, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                custom( C::SaveMatrices, "Save matrices now", {}, RowWhen::RunningOnly ),
                mirrored( custom( C::ChannelTable, "Processing channels" ) ),
                mirrored( custom( C::FftFilter, "FFT filter" ) ),
            } } } },
        { "##sec_results", Icon::kSnapshots, "Results", true, nullptr, nullptr, RowWhen::RunningOnly, {
            { nullptr, nullptr, nullptr, { custom( C::Results, "Results retained memory" ) } } } },
        { "##sec_runstring", Icon::kRunstring, "Runstring", false, nullptr, nullptr, RowWhen::SetupOnly, {
            { nullptr, nullptr, nullptr, { custom( C::Runstring, "Runstring" ) } } } },
    } } );

    spec.push_back( { RailTab::System, {
        { "##sec_system", Icon::kSystem, "System", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                custom( C::SystemCards, "System picker", { "--system" } ),
                custom( C::Workspace, "Workspace folder", { "--path" } ),
            } } } },
        { "##sec_physical", Icon::kPhysical, "Physical parameters", true, nullptr, nullptr, RowWhen::Always, {
            { "##sub_rates", Icon::kRates, "Rates", {
                custom( C::SystemParams, "Rates", {}, RowWhen::Always, static_cast<int>( SystemParamGroup::Rates ) ) } },
            { "##sub_interactions", Icon::kInteractions, "Interactions", {
                custom( C::SystemParams, "Interactions", {}, RowWhen::Always, static_cast<int>( SystemParamGroup::Interactions ) ) } },
            { "##sub_masses", Icon::kMasses, "Masses & constants", {
                custom( C::SystemParams, "Masses and constants", {}, RowWhen::Always, static_cast<int>( SystemParamGroup::Masses ) ) } },
        } },
        { "##sec_tetm", Icon::kPolarisation, "TE\xE2\x80\x93TM splitting", true, "gptetm",
          "Needs system gptetm. Switch the system in System > System.", RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                systemParam( "delta_LT", "\xCE\xB4_LT", "eV", false ),
                systemParam( "g_pm", "g_pm", "eV*mum^2", false ),
            } } } },
    } } );

    spec.push_back( { RailTab::Grid, {
        { "##sec_grid", Icon::kGrid, "Grid", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                custom( C::GridPoints, "Points grid size N", { "--N" } ),
                custom( C::GridSpacing, "Spacing dx dy" ),
                custom( C::GridSize, "Size L system size", { "--L" } ),
                custom( C::GridReset, "Reset grid fields", {}, RowWhen::SetupOnly ),
            } } } },
        { "##sec_boundary", Icon::kBoundaries, "Boundaries", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::Boundary, "Boundary conditions", { "--boundary" } ) } } } },
        { "##sec_zones", Icon::kZones, "Refinement zones", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::Zones, "Refinement zones zone x2 x4 x8 auto generate", { "--zone" } ) } } } },
    } } );

    spec.push_back( { RailTab::InitialState, {
        { "##sec_random", Icon::kInitialState, "Random noise", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                custom( C::InitRandom, "Random noise initial state", { "--initRandom" }, RowWhen::Always, 0 ),
                custom( C::InitRandom, "Amplitude", {}, RowWhen::Always, 1 ),
                custom( C::InitRandom, "Distribution", {}, RowWhen::Always, 2 ),
                param( "--seed" ),
                custom( C::InitRandom, "Correlation", {}, RowWhen::Always, 3 ),
            } } } },
        { "##sec_init_env", Icon::kEnvelope, "Envelopes", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::EnvelopeHint, "Envelopes initial state", { "--envelope" } ) } } } },
    } } );

    spec.push_back( { RailTab::TimeSolver, {
        { "##sec_time", Icon::kTimeSolver, "Time", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { param( "--tmax" ), param( "--tstep" ), param( "--timeline-offset" ) } } } },
        { "##sec_solver", Icon::kSolver, "Solver", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                custom( C::SolverScheme, "Scheme execution adaptive", { "--solver" }, RowWhen::SetupOnly ),
                param( "--rkvdt", RowWhen::RunningOnly ),
                param( "--tol", RowWhen::RunningOnly ),
                custom( C::DtSchedule, "dt schedule", { "--dt-adaptive" } ),
                custom( C::ZoneSubsteps, "Substeps per base step zones refinement" ),
            } },
            { "##sub_imag", Icon::kRates, "Imaginary time", {
                param( "--imagTimeEnabled" ), param( "--imagTime" ), param( "-bake" ) } } } },
        { "##sec_noise", Icon::kNoise, "Stochastic noise", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                systemParam( "stochastic_amplitude", "stochastic_amplitude", nullptr, true ),
                param( "--noiseType" ), param( "--noiseCorrLength" ), param( "--rngEngine" ),
            } } } },
    } } );

    spec.push_back( { RailTab::Output, {
        { "##sec_files", Icon::kOutput, "Files", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::OutputFiles, "File output phases history matrices", { "--output", "--historyMatrix" } ) } } } },
        { "##sec_channels", Icon::kChannels, "Processing channels", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::ChannelTable, "Processing channels cadence at times", kChannelKeys ) } } } },
        { "##sec_fft", Icon::kSpectrum, "FFT filter", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, { custom( C::FftFilter, "FFT filter", kFftKeys ) } } } },
    } } );

    spec.push_back( { RailTab::Hardware, {
        { "##sec_device", Icon::kHardware, "Device", true, nullptr, nullptr, RowWhen::Always, {
            { nullptr, nullptr, nullptr, {
                param( "--precision" ),
                custom( C::Backend, "Backend", { "--backend" } ),
                custom( C::Device, "Device", { "--gpu" } ),
                param( "--threads" ),
            } } } },
        { "##sec_shape", Icon::kSolver, "Launch shape", false, nullptr, nullptr, RowWhen::SetupOnly, {
            { nullptr, nullptr, nullptr, { custom( C::LaunchShape, "Threads per block subgrid fused tile batch stencil" ) } } } },
    } } );

    return spec;
}

}

std::string systemParamLabel( const std::string& name ) {
    static const std::map<std::string, std::string> kLabels = {
        { "gamma_c", "\xCE\xB3_c" },
        { "gamma_r", "\xCE\xB3_r" },
        { "delta_LT", "\xCE\xB4_LT" },
        { "h_bar_s", "\xC4\xA7" },
        { "stochastic_amplitude", "Stochastic amplitude" },
    };
    const auto it = kLabels.find( name );
    return it == kLabels.end() ? name : it->second;
}

SystemParamGroup systemParamGroup( const std::string& unit ) {
    if ( unit.find( "eV" ) != std::string::npos || unit.find( "mum^2" ) != std::string::npos ) return SystemParamGroup::Interactions;
    if ( !unit.empty() ) return SystemParamGroup::Rates;
    return SystemParamGroup::Masses;
}

const std::vector<SpecTab>& propertySpec() {
    static const std::vector<SpecTab> spec = buildSpec();
    return spec;
}

const SpecTab* propertySpecFor( RailTab tab ) {
    for ( const SpecTab& t : propertySpec() )
        if ( t.tab == tab ) return &t;
    return nullptr;
}

const std::vector<HiddenKey>& hiddenKeys() {
    static const std::vector<HiddenKey> keys = {
        { "--timeline", "Replay timeline: loaded by --timeline, shown in the Timeline window." },
        { "--historyStartTime", "History Matrix window." },
        { "--historyEndTime", "History Matrix window." },
        { "--historySubsample", "History Matrix window." },
        { "--historyStartX", "History Matrix window." },
        { "--historyStartY", "History Matrix window." },
        { "--historyEndX", "History Matrix window." },
        { "--historyEndY", "History Matrix window." },
    };
    return keys;
}

bool specNamesKey( const char* key ) {
    for ( const SpecTab& t : propertySpec() )
        for ( const SpecSection& s : t.sections )
            for ( const SpecSub& sub : s.subs )
                for ( const SpecRow& r : sub.rows )
                    if ( r.key && std::strcmp( r.key, key ) == 0 ) return true;
    return false;
}

bool isGuiEditable( const ParameterDescriptor& d ) {
    return d.cli_key && ( d.set || d.structural ) && !d.launch_directive && !d.cpu_only;
}

SpecAudit auditPropertySpec( const std::vector<ParameterDescriptor>& registry ) {
    SpecAudit audit;
    std::map<std::string, int> uses;
    std::set<std::string>      optional_keys;

    for ( const SpecTab& t : propertySpec() )
        for ( const SpecSection& s : t.sections )
            for ( const SpecSub& sub : s.subs )
                for ( const SpecRow& r : sub.rows ) {
                    if ( r.mirror ) continue;
                    if ( r.key ) {
                        ++uses[r.key];
                        if ( r.optional || r.label ) optional_keys.insert( r.key );
                    }
                    for ( const char* k : r.covers ) ++uses[k];
                }
    for ( const HiddenKey& h : hiddenKeys() ) ++uses[h.key];

    std::set<std::string> known;
    for ( const ParameterDescriptor& d : registry )
        if ( d.cli_key ) known.insert( d.cli_key );

    for ( const auto& [key, n] : uses ) {
        if ( n > 1 ) audit.duplicated.push_back( key );
        if ( !known.count( key ) && !optional_keys.count( key ) ) audit.unknown.push_back( key );
    }
    for ( const ParameterDescriptor& d : registry ) {
        if ( !isGuiEditable( d ) ) continue;
        if ( d.system_scoped ) continue;
        if ( !uses.count( d.cli_key ) ) audit.missing.push_back( d.cli_key );
    }
    return audit;
}

}

#endif
