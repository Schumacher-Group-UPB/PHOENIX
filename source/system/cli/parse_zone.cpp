/**
 * @file parse_zone.cpp
 * @brief The `--zone` clause: adapter between the command line, the run's grid, solver and envelopes, and the
 * host-only zone library (zone_spec.hpp, patch_hierarchy.hpp).
 */

#include <algorithm>
#include <cstdio>
#include <string>
#include <variant>
#include <vector>

#include "dsl/substitution.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "solver/iterator/scheme_specs.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/kernel_binding.hpp"
#include "system/cli_clause_helpers.hpp"
#include "system/patch_hierarchy.hpp"
#include "system/zone_edit.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Collects the footprints of every spatially localized envelope term.
 * A term qualifies when it is a parametric shape with a positive width on at least one axis; loaded and
 * formula terms carry no position or width. The position is the term's initial one: movement and time
 * dependence are ignored. `type local` terms live on a grid normalized to -1..1 and are scaled to mum.
 * @param[in] sys [const SystemParameters&] Parameters holding the envelope registry and the domain size.
 * @return [std::vector<Zones::EnvelopeFootprint>] Footprints in slot and term order.
 */
std::vector<Zones::EnvelopeFootprint> envelopeFootprints( const SystemParameters& sys ) {
    std::vector<Zones::EnvelopeFootprint> out;
    for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
        const Envelope* env = slot.envelope;
        if ( !env ) continue;
        for ( std::size_t t = 0; t < env->x.size(); ++t ) {
            if ( t < env->load_path.size() && !env->load_path[t].empty() ) continue;
            if ( t < env->expr.size() && !env->expr[t].empty() ) continue;
            double sx = 1.0, sy = 1.0;
            if ( t < env->type.size() &&
                 ( Type::uint32( env->type[t] ) & Type::uint32( Envelope::EnvType::Local ) ) != 0 ) {
                sx = double( sys.p.L_x ) / 2.0;
                sy = double( sys.p.L_y ) / 2.0;
            }
            Zones::EnvelopeFootprint fp;
            fp.slot = slot.name;
            fp.x = double( env->x[t] ) * sx;
            fp.y = double( env->y[t] ) * sy;
            fp.wx = double( env->width_x[t] ) * sx;
            fp.wy = double( env->width_y[t] ) * sy;
            out.push_back( fp );
        }
    }
    return out;
}

}

void SystemParameters::parseZoneClauses( int argc, char** argv ) {
    zones.clear();
    zone_hierarchy.reset();

    std::vector<Zones::ZoneRequest> requests;
    Envelope::setUnitSystem( unitsReady() ? &units() : nullptr );
    const Zones::QuantityReader reader = []( const std::string& what, const std::string& token ) {
        std::string text = token;
        char* single[1] = { text.data() };
        int index = 0;
        return double( Envelope::readQuantity( single, 1, what, index, "mum" ) );
    };
    for ( int i = 1; i < argc; ++i ) {
        if ( !argv[i] || std::string( argv[i] ) != "--zone" ) continue;
        const int end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, i + 1 );
        std::vector<std::string> tokens;
        for ( int k = i + 1; k < end && !cli::isBlockSeparator( argv[k] ); ++k ) tokens.push_back( argv[k] );
        requests.push_back( Zones::parseZoneTokens( tokens, reader ) );
        i = end - 1;
    }
    if ( requests.empty() ) return;

    const Zones::ZoneResolution resolved = resolveZoneRequests( requests );
    for ( const std::string& n : resolved.notes ) print::info( n );
    for ( const std::string& w : resolved.warnings ) print::warn( w );
    applyZones( mergeZones( resolved.zones, zoneGrid() ) );
}

Zones::GridSpec SystemParameters::zoneGrid() const {
    Zones::GridSpec grid;
    grid.nx = int( p.N_c );
    grid.ny = int( p.N_r );
    grid.Lx = double( p.L_x );
    grid.Ly = double( p.L_y );
    grid.periodic_x = p.periodic_boundary_x;
    grid.periodic_y = p.periodic_boundary_y;
    return grid;
}

Zones::ZoneRules SystemParameters::zoneRules() const {
    Zones::ZoneRules rules;
    rules.ssfm = iterator == "SSFM";
    if ( !rules.ssfm ) rules.k_max = schemeSpec( iterator ).maxStage();
    rules.stencil_radius = std::max( 1, System::requiredStencilRadius( System::activeDocument(), hamilton_stencil ) );
    const auto amplitude = system_values.find( "stochastic_amplitude" );
    const bool stochastic = amplitude != system_values.end() && std::holds_alternative<Type::real>( amplitude->second ) &&
                            std::get<Type::real>( amplitude->second ) != Type::real( 0 );
    rules.restriction = Zones::restrictionFor( stochastic );
    return rules;
}

Zones::ZoneResolution SystemParameters::resolveZoneRequests( const std::vector<Zones::ZoneRequest>& requests ) const {
    const Zones::ZoneRules rules = zoneRules();
    return Zones::resolveZones( requests, envelopeFootprints( *this ), zoneGrid(), Zones::ringWidth( rules.k_max, rules.stencil_radius ) );
}

std::vector<Zones::Zone> SystemParameters::mergeZones( const std::vector<Zones::Zone>& list, const Zones::GridSpec& grid ) {
    std::vector<Zones::Zone> merged = Zones::mergeContainedZones( list, grid );
    if ( merged.size() != list.size() )
        print::info( "Refinement zones: " + std::to_string( list.size() - merged.size() ) + " zone(s) lie inside a zone of the same factor and were merged into it." );
    return merged;
}

void SystemParameters::applyZones( const std::vector<Zones::Zone>& list ) {
    zones.clear();
    zone_hierarchy.reset();
    zone_hierarchy = Zones::validateZones( list, zoneGrid(), zoneRules() );
    zones = list;
}

double SystemParameters::zoneBytesPerCell() const {
    double bytes_per_cell = 0;
    const System::SystemDocument& doc = System::activeDocument();
    for ( const int mi : doc.stateMatrices() ) {
        const System::MatrixDecl& m = doc.matrices[std::size_t( mi )];
        bytes_per_cell += double( DSL::vectorTypeSize( DSL::resolveType( m.types, precision, m.name ) ) ) * m.group_count * 2.0;
    }
    return bytes_per_cell;
}

std::string SystemParameters::zoneSummary() const {
    if ( zones.empty() || !zone_hierarchy ) return {};

    const double bytes_per_cell = zoneBytesPerCell();
    return "Refinement zones (state memory counts " + std::to_string( int( bytes_per_cell ) ) +
           " bytes per cell: every state component, current and step buffer):\n" + zone_hierarchy->describe( bytes_per_cell );
}

void SystemParameters::reportZones() const {
    if ( zones.empty() || !zone_hierarchy ) return;
    print::info( "--zone is experimental: " + std::to_string( zones.size() ) +
                 " zone(s) refine the base grid (noise, adaptive stepping, imaginary time, FFT and a host-refreshed envelope chain are refused)." );
    print::info( zoneSummary() );
}

}
