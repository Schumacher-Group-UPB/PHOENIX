#include "system/definition/envelope_compute.hpp"

#include "system/definition/active_system.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::System {

DSL::EnvGeometry envelopeGeometry( const SystemParameters& sys ) {
    DSL::EnvGeometry g;
    g.L_x = sys.p.L_x;
    g.L_y = sys.p.L_y;
    g.dx = sys.p.dx;
    g.dy = sys.p.dy;
    g.N_c = int( sys.p.N_c );
    g.N_r = int( sys.p.N_r );
    g.halo = int( sys.p.halo_size );
    g.row_offset = int( sys.p.subgrid_row_offset );
    g.stage_stride = int( sys.p.subgrid_N2_with_halo );
    return g;
}

bool envelopeComputeSpec( const Envelope& env, const std::string& slot,
                          const std::vector<DSL::VectorType>& types,
                          DSL::PrecisionCeiling ceiling, DSL::EnvSlotSpec& out ) {
    if ( env.groupSize() <= 0 )
        return false;
    // An operator chain is host-evaluated (per-term temporal factors); the
    // generated helper only implements the additive layer model.
    if ( env.isChain() )
        return false;
    // A file-loaded term needs the cache matrix on the host; the generated
    // helper cannot reproduce it, so the slot stays on the host/cached path.
    for ( const std::string& p : env.load_path )
        if ( !p.empty() ) return false;

    out.slot = slot;
    out.elem = DSL::resolveType( types, ceiling, slot );
    out.complex_family = out.elem == DSL::VectorType::Complex32 || out.elem == DSL::VectorType::Complex64;
    out.layers.assign( std::size_t( env.groupSize() ), DSL::EnvLayerSpec{} );

    for ( int i = 0; i < env.size(); ++i ) {
        const int g = env.group_identifier[std::size_t( i )];
        if ( g < 0 || g >= int( out.layers.size() ) ) continue;
        DSL::EnvTermSpec t;
        t.amp = env.amp[std::size_t( i )];
        t.width_x = env.width_x[std::size_t( i )];
        t.width_y = env.width_y[std::size_t( i )];
        t.x = env.x[std::size_t( i )];
        t.y = env.y[std::size_t( i )];
        t.exponent = env.exponent[std::size_t( i )];
        t.k0_x = env.k0_x[std::size_t( i )];
        t.k0_y = env.k0_y[std::size_t( i )];
        t.m = env.m[std::size_t( i )];
        t.ring = env.type[std::size_t( i )] & Envelope::EnvType::Ring;
        t.normalize = env.type[std::size_t( i )] & Envelope::EnvType::Normalize;
        t.outer_exponent = env.type[std::size_t( i )] & Envelope::EnvType::OuterExponent;
        t.local = env.type[std::size_t( i )] & Envelope::EnvType::Local;
        if ( env.type[std::size_t( i )] & Envelope::EnvType::Sech )          t.shape = 1;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Lorentz )  t.shape = 2;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Disk )     t.shape = 3;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Parabola ) t.shape = 4;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Sinc )     t.shape = 5;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Exp )      t.shape = 6;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Lattice )  t.shape = 7;
        else if ( env.type[std::size_t( i )] & Envelope::EnvType::Cross )    t.shape = 8;
        else                                                                 t.shape = 0;
        t.behavior = int( env.behavior[std::size_t( i )] );
        if ( i < int( env.move_kind.size() ) ) {
            t.move.kind = int( env.move_kind[std::size_t( i )] );
            t.move.p1 = env.move_p1[std::size_t( i )];
            t.move.p2 = env.move_p2[std::size_t( i )];
            t.move.p3 = env.move_p3[std::size_t( i )];
            t.move.p4 = env.move_p4[std::size_t( i )];
            if ( i < int( env.move_points.size() ) )
                t.move.points = env.move_points[std::size_t( i )];
        }
        out.layers[std::size_t( g )].terms.push_back( std::move( t ) );
    }

    // Per-layer inline decision. Explicit `device` inlines everything; explicit
    // `cached` reads everything (a moving layer is then frozen at t=0); `auto`
    // inlines exactly the moving layers and caches the static ones — the hybrid.
    // Use the RESOLVED mode: `cached` on a moving slot resolves to device, so its
    // moving layers are inlined instead of being frozen.
    const Envelope::ComputeMode cm = env.resolvedComputeMode();
    const bool all_inline = env.compute_mode == Envelope::ComputeMode::Device;
    for ( DSL::EnvLayerSpec& layer : out.layers ) {
        bool moving = false;
        for ( const DSL::EnvTermSpec& t : layer.terms )
            if ( t.move.kind != 0 ) { moving = true; break; }
        layer.inline_layer = all_inline || ( cm == Envelope::ComputeMode::Device && moving );
    }
    return true;
}

std::vector<DSL::EnvSlotSpec> inlineEnvelopeSpecs( const SystemParameters& sys,
                                                   const std::map<std::string, std::vector<bool>>* forced ) {
    std::vector<DSL::EnvSlotSpec> specs;
    const SystemDocument& doc = activeDocument();
    for ( const EnvelopeSlot& s : sys.envelope_registry.slots() ) {
        if ( !s.envelope ) continue;
        if ( s.envelope->resolvedComputeMode() != Envelope::ComputeMode::Device ) continue;
        const MatrixDecl* m = doc.matrix( s.name );
        if ( !m ) continue;
        DSL::EnvSlotSpec spec;
        if ( !envelopeComputeSpec( *s.envelope, s.name, m->types, sys.precision, spec ) ) continue;
        // Adaptive override: layers the detector has found stationary are read
        // from the (filled) matrix instead of being recomputed inline.
        if ( forced ) {
            const auto it = forced->find( s.name );
            if ( it != forced->end() )
                for ( std::size_t g = 0; g < spec.layers.size() && g < it->second.size(); ++g )
                    if ( it->second[g] ) spec.layers[g].inline_layer = false;
        }
        bool any_inline = false;
        for ( const DSL::EnvLayerSpec& l : spec.layers )
            if ( l.inline_layer ) any_inline = true;
        if ( !any_inline ) continue; // fully cached now: not an inline slot at all
        specs.push_back( std::move( spec ) );
    }
    return specs;
}

} // namespace PHOENIX::System
