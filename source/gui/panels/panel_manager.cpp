#ifdef SFML_RENDER

#include "gui/panels/panel_manager.hpp"

#include <algorithm>
#include <type_traits>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void PanelManager::add( GuiContext& ctx, int initial_selected ) {
    const int W = static_cast<int>( ctx.system().p.N_c );
    const int H = static_cast<int>( ctx.system().p.N_r );

    const int id = next_panel_id_++;
    const std::string label = ctx.matrices.validIndex( initial_selected )
                              ? ctx.matrices[initial_selected].label
                              : "View " + std::to_string( id );

    MatrixPanel p;
    p.selected      = initial_selected;
    p.panel_id      = id;
    p.open          = true;
    p.title         = label + "##view_" + std::to_string( id );
    p.saved_dock_id = ctx.dock.default_dock_id;              // auto-dock into the right-side node
    p.subsample_3d  = std::max( 1, std::max( W, H ) / 200 ); // ≈100×100 initial display
    p.image.init( W, H, p.subsample_3d );
    // Paint from the current host mirror at once, even if the solver is paused
    // (the per-tick gate would otherwise leave a fresh panel black until the
    // next published frame).
    p.needs_redraw = true;

    panels.push_back( std::move( p ) );
}

int PanelManager::addResult( GuiContext& ctx, const std::string& label,
                             std::vector<Type::complex>&& complex_data,
                             std::vector<Type::real>&& real_data, bool is_complex,
                             int N_c, int N_r, double L_x, double L_y, double t ) {
    if ( N_c <= 0 || N_r <= 0 ) return 0;
    if ( complex_data.empty() && real_data.empty() ) return 0;

    const int id = next_panel_id_++;

    MatrixPanel p;
    p.selected      = -1; // unbound: no registry row belongs to this panel
    p.panel_id      = id;
    p.open          = true;
    p.title         = label + " [result]##view_" + std::to_string( id );
    p.saved_dock_id = ctx.dock.default_dock_id;
    p.is_result     = true;
    p.frozen        = true;

    p.result_is_complex = is_complex;
    p.result_complex    = std::move( complex_data );
    p.result_real       = std::move( real_data );
    p.result_N_c        = N_c;
    p.result_N_r        = N_r;
    p.result_label      = label;
    p.result_L_x        = (float)L_x;
    p.result_L_y        = (float)L_y;
    p.result_t          = t;

    p.subsample_3d = std::max( 1, std::max( N_c, N_r ) / 200 );
    p.image.init( N_c, N_r, p.subsample_3d );
    // Painted by the panel's own refreshResultIfDirty() on its first render;
    // there is no live updateAll() path without a solver.
    p.result_dirty = true;

    panels.push_back( std::move( p ) );
    return id;
}

bool PanelManager::addFromState( GuiContext& ctx, const PanelLayoutState& state ) {
    if ( state.panel_id >= next_panel_id_ )
        next_panel_id_ = state.panel_id + 1;

    int idx = -1;
    for ( int i = 0; i < ctx.matrices.count(); i++ ) {
        if ( ctx.matrices[i].label == state.matrix_label ) {
            idx = i;
            break;
        }
    }
    if ( idx < 0 ) return false;

    const int W = static_cast<int>( ctx.system().p.N_c );
    const int H = static_cast<int>( ctx.system().p.N_r );

    MatrixPanel p;
    p.selected      = idx;
    p.panel_id      = state.panel_id;
    p.open          = true;
    p.title         = ctx.matrices[idx].label + "##view_" + std::to_string( state.panel_id );
    p.saved_dock_id = 0; // let the restored imgui.ini re-dock by window ID
    p.subsample_3d  = std::max( 1, std::max( W, H ) / 200 );

    // The restored state carries its own stride, so size the texture AFTER it is
    // applied, then paint once from the current mirror.
    applyPanelLayoutState( p, state );
    p.image.init( W, H, std::max( 1, p.subsample_3d ) );
    p.needs_redraw = true;

    panels.push_back( std::move( p ) );
    return true;
}

void PanelManager::clear() {
    panels.clear();
}

void PanelManager::removeClosed() {
    panels.erase(
        std::remove_if( panels.begin(), panels.end(),
                        []( const MatrixPanel& p ) { return !p.open; } ),
        panels.end() );
}

std::vector<std::string> PanelManager::openTitles() const {
    std::vector<std::string> titles;
    for ( const auto& p : panels )
        if ( p.open ) titles.push_back( p.title );
    return titles;
}

void PanelManager::updateAll( GuiContext& ctx ) {
    for ( auto& p : panels ) update( ctx, p );
}

void PanelManager::updateDirty( GuiContext& ctx ) {
    // One-shot redraws requested while the solver is paused/absent. No cadence:
    // a deliberate change (source or colorize) must be shown exactly once.
    for ( auto& p : panels ) {
        if ( p.is_result || p.frozen || !p.needs_redraw ) continue;
        if ( !ctx.matrices.validIndex( p.selected ) ) { p.needs_redraw = false; continue; }
        const auto& desc = ctx.matrices[p.selected];
        if ( !desc.available ) { p.needs_redraw = false; continue; }
        // Retry next frame if the solver held the display mutex mid-publish.
        p.needs_redraw = !blitLive( ctx, p, desc );
    }
}

void PanelManager::update( GuiContext& ctx, MatrixPanel& p ) {
    // A result panel has no registry row left (selected == -1) and no solver
    // behind it: it re-renders from the buffer it retained at stop, and only
    // when one of its colorize controls changed.
    if ( p.is_result ) {
        refreshResultIfDirty( ctx, p );
        return;
    }
    if ( p.frozen ) return; // panel is frozen — skip all updates
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    const auto& desc = ctx.matrices[p.selected];
    if ( !desc.available ) return;

    // The solver publishes host pixels once per output tick; the GUI renders at
    // vsync. Rebuild the texture only when the published frame changed, or when
    // a control asked for a one-shot refresh. Without this gate a 4096² panel
    // re-colorized 16.7M pixels and re-uploaded 200 MB of vertices every frame.
    const bool fresh_data = ( ctx.frame.mirror_serial != p.last_mirror_serial );
    if ( !fresh_data && !p.needs_redraw ) return;

    // `download_every` now decimates published frames rather than rendered
    // frames: skip a tick's worth of texture rebuilds, but keep the counter and
    // the serial in step so a skipped frame is not reconsidered next frame.
    if ( fresh_data ) {
        p.last_mirror_serial = ctx.frame.mirror_serial;
        const int cadence    = std::max( 1, p.download_every );
        if ( p.download_counter++ % cadence != 0 && !p.needs_redraw ) return;
    }

    // A full refresh supersedes any pending one-shot request. A busy display
    // mutex means the solver is publishing a frame: skip the rebuild instead of
    // blocking the render thread, and keep needs_redraw so the next frame
    // retries (the mirror serial is consumed either way, so this cannot spin).
    p.needs_redraw = false;
    if ( !blitLive( ctx, p, desc ) ) p.needs_redraw = true;
}

bool PanelManager::blitLive( GuiContext& ctx, MatrixPanel& p, const MatrixDescriptor& desc ) {
    ColorPalette& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );

    // Use getDisplayData() instead of getHostPtr(): the GUI must not trigger a
    // device read from its own thread, and a multi-group envelope matrix must be
    // shown as the sum over its groups, not as group 0 alone. The mirror is
    // refreshed on the solver thread under the same display mutex. The lock is
    // taken non-blocking: a solver publishing a frame must never freeze the GUI.
    std::unique_lock<std::mutex> lock;
    if ( !ctx.solver_ctl.lockDisplay( lock ) ) return false;
    if ( desc.complex_mat ) {
        const auto& hd = desc.complex_mat->getDisplayData();
        blit<Type::complex>( p, hd.data(), hd.size(), cp, /*append_history=*/true );
    } else if ( desc.real_mat ) {
        const auto& hd = desc.real_mat->getDisplayData();
        blit<Type::real>( p, hd.data(), hd.size(), cp, /*append_history=*/true );
    } else {
        return false;
    }
    return true;
}

void PanelManager::refreshResultIfDirty( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.is_result || !p.result_dirty ) return;
    p.result_dirty = false;

    // The retained buffer — not the live grid — defines this panel's geometry.
    // After a relaunch at a different --N the image may have been sized for a
    // different run, so pin it to what was actually captured.
    if ( p.result_N_c <= 0 || p.result_N_r <= 0 ) return;
    const int stride = std::max( 1, p.subsample_3d );
    if ( p.image.width != p.result_N_c || p.image.height != p.result_N_r || p.image.stride != stride )
        p.image.init( p.result_N_c, p.result_N_r, stride );

    // Same transform + colormap pipeline as the live path, run over data the
    // panel OWNS. No display lock: no solver thread can be writing this copy.
    ColorPalette& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );
    if ( p.result_is_complex )
        blit<Type::complex>( p, p.result_complex.data(), p.result_complex.size(), cp,
                             /*append_history=*/false );
    else
        blit<Type::real>( p, p.result_real.data(), p.result_real.size(), cp,
                          /*append_history=*/false );
}

std::size_t PanelManager::retainedResultBytes() const {
    std::size_t total = 0;
    for ( const auto& p : panels )
        total += p.retainedBytes();
    return total;
}

template <typename T>
void PanelManager::blit( MatrixPanel& p, const T* data, std::size_t count, ColorPalette& cp,
                         bool append_history ) {
    const int W = p.image.width, H = p.image.height;
    if ( W == 0 || H == 0 ) return;
    if ( !data || count < (std::size_t)W * (std::size_t)H ) return;

    BlitOptions opt;
    opt.display_mode     = p.display_mode;
    opt.log_scale        = p.log_scale;
    opt.fft_shift        = p.fft_shift;
    opt.use_manual_range = p.use_manual_range;
    opt.manual_min       = p.manual_min;
    opt.manual_max       = p.manual_max;
    opt.stride           = std::max( 1, p.subsample_3d );

    const BlitRange r = pixelBlit<T>( p.image, data, count, opt, cp );
    if ( !r.valid ) return;

    if ( append_history ) {
        p.hist_max.push_back( (float)r.raw_max );
        p.hist_min.push_back( (float)r.raw_min );
        trimFront( p.hist_max, MatrixPanel::kMaxHist );
        trimFront( p.hist_min, MatrixPanel::kMaxHist );
    } else {
        // Result re-render: this is the same instant in a new display mode,
        // not a new time sample. Leave the run's history series untouched
        // and publish the range separately for the readout and colorbar.
        p.result_vmin        = r.raw_min;
        p.result_vmax        = r.raw_max;
        p.result_range_valid = true;
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
