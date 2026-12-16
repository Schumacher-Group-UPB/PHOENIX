/**
 * @file tracked_topology.cpp
 * @brief Engine registration and overlay caching for tracked vortex regions.
 */

#include "gui/windows/tracked_topology.hpp"

#ifdef SFML_RENDER

#include <algorithm>

#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

void TrackedTopologySeries::add( TrackedTopology t ) {
    tracks.push_back( std::move( t ) );
}

int TrackedTopologySeries::create( GuiContext& ctx, int matrix_idx, const std::string& matrix_name,
                                   const std::string& label, double cx, double cy, double radius ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return -1;

    PHOENIX::Analysis::TopologyTrackSpec spec;
    spec.matrix   = matrix_name;
    spec.tag      = label;
    spec.center_x = cx;
    spec.center_y = cy;
    spec.radius   = radius;

    int idx = -1;
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        idx = eng->addTopology( spec );
    }

    TrackedTopology tt;
    tt.matrix_idx = matrix_idx;
    tt.engine_idx = idx;
    tt.matrix     = matrix_name;
    tt.label      = label;
    tt.center_x   = cx;
    tt.center_y   = cy;
    tt.radius     = radius;
    tracks.push_back( std::move( tt ) );

    ctx.windows.topology.open = true;
    ctx.system().ensureAnalysisChannel( PHOENIX::OutputChannel::Stats );
    return idx;
}

bool TrackedTopologySeries::remove( GuiContext& ctx, int engine_idx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return false;
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        if ( !eng->removeTopology( engine_idx ) ) return false;
    }
    tracks.erase( std::remove_if( tracks.begin(), tracks.end(),
                                  [&]( const TrackedTopology& t ) { return t.engine_idx == engine_idx; } ),
                  tracks.end() );
    for ( auto& t : tracks )
        if ( t.engine_idx > engine_idx ) --t.engine_idx;
    return true;
}

void TrackedTopologySeries::updateMeta( int engine_idx, double cx, double cy, double radius,
                                        const std::string& label ) {
    for ( auto& t : tracks ) {
        if ( t.engine_idx != engine_idx ) continue;
        t.center_x = cx;
        t.center_y = cy;
        t.radius   = radius;
        t.label    = label;
        return;
    }
}

void TrackedTopologySeries::sample( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return;

    const auto display_guard = ctx.solver_ctl.scopedDisplay();
    if ( !display_guard ) return;
    for ( auto& tr : tracks ) {
        if ( tr.engine_idx < 0 ) continue;
        PHOENIX::Analysis::TopologySeriesView v;
        if ( !eng->topologyAt( tr.engine_idx, v ) ) continue;
        if ( v.vortices && !v.vortices->empty() ) tr.latest = v.vortices->back();
        if ( v.times && !v.times->empty() )       tr.latest_t = v.times->back();
        if ( v.total_charge && !v.total_charge->empty() ) tr.latest_charge = v.total_charge->back();
        if ( v.vortex_count && !v.vortex_count->empty() )
            tr.latest_count = (int)v.vortex_count->back();
    }
}

const TrackedTopology* TrackedTopologySeries::forMatrix( const std::string& matrix_name ) const {
    for ( const auto& t : tracks )
        if ( t.enabled && t.matrix == matrix_name ) return &t;
    return nullptr;
}

}

#endif
