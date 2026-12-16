/**
 * @file setup_launch_preview.cpp
 * @brief Summary of the envelopes and initial randomization a runstring would launch.
 */

#ifdef SFML_RENDER

#include "gui/windows/detail/launch_preview.hpp"

#include <algorithm>
#include <filesystem>
#include <variant>

#include "misc/shortest_real.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/envelope.hpp"
#include "system/system_parameters.hpp"

#include "gui/core/launch_runstring.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr int kMaxListedComponents = 3; ///< Components named in a slot summary before the rest is counted.

/**
 * @brief Whether @p name starts with @p prefix.
 * @param[in] name [const std::string&] Slot name.
 * @param[in] prefix [const char*] Expected prefix.
 * @return [bool] true when @p name begins with @p prefix.
 */
bool startsWith( const std::string& name, const char* prefix ) {
    return name.rfind( prefix, 0 ) == 0;
}

/**
 * @brief Describes the components of an envelope on one line and reports files that do not exist.
 * @param[in] env [const Envelope&] Envelope to describe.
 * @param[in] slot [const std::string&] Slot name, used in the warnings.
 * @param[in,out] warnings [std::vector<std::string>&] Receives one warning per missing file.
 * @return [std::string] E.g. `2 components: gauss A=100, file mask.npy`.
 */
std::string describeEnvelope( const Envelope& env, const std::string& slot, std::vector<std::string>& warnings ) {
    const int n = env.size();
    std::string text = std::to_string( n ) + ( n == 1 ? " component: " : " components: " );
    for ( int i = 0; i < n; ++i ) {
        if ( i == kMaxListedComponents ) {
            text += ", +" + std::to_string( n - kMaxListedComponents ) + " more";
            break;
        }
        if ( i ) text += ", ";
        if ( !env.load_path[(std::size_t)i].empty() ) {
            const std::string& path = env.load_path[(std::size_t)i];
            text += "file " + std::filesystem::path( path ).filename().string();
            std::error_code ec;
            if ( !std::filesystem::exists( path, ec ) )
                warnings.push_back( slot + ": file '" + path + "' was not found." );
        } else {
            text += env.s_type[(std::size_t)i] + " A=" + shortestReal( env.amp[(std::size_t)i] );
        }
    }
    return text;
}

}

int LaunchPreview::filledSlots() const {
    return (int)std::count_if( slots.begin(), slots.end(), []( const SlotPreview& s ) { return !s.empty; } );
}

LaunchPreview previewLaunch( const std::string& runstring ) {
    LaunchPreview out;
    LaunchCandidate cand = prepareLaunch( runstring );
    out.warnings         = std::move( cand.warnings );
    if ( !cand.ok() ) {
        out.errors = std::move( cand.errors );
        return out;
    }
    out.parsed = true;

    const SystemParameters& sys = *cand.system;
    bool pump_declared = false, pump_filled = false, initial_declared = false, initial_filled = false;
    for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
        SlotPreview preview;
        preview.name  = slot.name;
        preview.empty = !slot.envelope || slot.envelope->size() == 0;
        preview.summary = preview.empty ? "empty" : describeEnvelope( *slot.envelope, slot.name, out.warnings );
        if ( startsWith( slot.name, "pump" ) ) {
            pump_declared = true;
            pump_filled |= !preview.empty;
        }
        if ( startsWith( slot.name, "initial_state" ) || startsWith( slot.name, "pulse" ) ) {
            initial_declared = true;
            initial_filled |= !preview.empty;
        }
        out.slots.push_back( std::move( preview ) );
    }

    out.random              = sys.randomly_initialize_system;
    out.random_amplitude    = (double)sys.random_system_amplitude;
    out.random_distribution = sys.init_noise_type;

    if ( pump_declared && !pump_filled )
        out.warnings.push_back( "No pump: every pump envelope is empty, so a driven-dissipative system only decays." );

    const auto stochastic = sys.system_values.find( "stochastic_amplitude" );
    const bool noisy      = stochastic != sys.system_values.end() && std::holds_alternative<Type::real>( stochastic->second )
                            && std::get<Type::real>( stochastic->second ) != Type::real( 0 );
    if ( initial_declared && !initial_filled && !out.random && !noisy )
        out.warnings.push_back( "The initial state is zero: random initialization is off and no initial_state or pulse envelope is set." );
    return out;
}

}

#endif
