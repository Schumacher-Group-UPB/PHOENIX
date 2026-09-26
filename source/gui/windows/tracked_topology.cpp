#include "gui/windows/tracked_topology.hpp"

#ifdef SFML_RENDER

#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"

namespace PHOENIX::Gui {

void TrackedTopologySeries::add( TrackedTopology t ) {
    tracks.push_back( std::move( t ) );
}

void TrackedTopologySeries::sample( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return;

    auto lk = ctx.solver_ctl.displayLock();
    for ( auto& tr : tracks ) {
        if ( tr.engine_idx < 0 ) continue;
        PHOENIX::Analysis::TopologySeriesView v;
        if ( !eng->topologyAt( tr.engine_idx, v ) ) continue;
        if ( v.vortices && !v.vortices->empty() ) tr.latest = v.vortices->back();
        if ( v.times && !v.times->empty() )       tr.latest_t = v.times->back();
    }
}

const TrackedTopology* TrackedTopologySeries::forMatrix( const std::string& matrix_name ) const {
    for ( const auto& t : tracks )
        if ( t.enabled && t.matrix == matrix_name ) return &t;
    return nullptr;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
