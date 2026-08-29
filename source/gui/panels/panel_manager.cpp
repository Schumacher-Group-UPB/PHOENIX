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
    p.image.init( W, H );

    panels.push_back( std::move( p ) );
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
    p.image.init( W, H );

    applyPanelLayoutState( p, state );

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

    // Download cadence: skip unless counter hits the threshold
    const int cadence = std::max( 1, p.download_every );
    if ( p.download_counter++ % cadence != 0 ) return;

    ColorPalette& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );

    // Use getDisplayData() instead of getHostPtr() to avoid the implicit
    // deviceToHostSync() that getHostPtr() triggers when host_is_ahead==false,
    // and because a multi-group envelope matrix must be shown as the sum over
    // its groups, not as group 0 alone.
    // We only ever read the mirror here under display_mutex; the solver writes
    // it only under the same mutex via syncDisplayMatrices(). No implicit GPU
    // transfer is needed or safe from the GUI thread.
    auto lock = ctx.solver_ctl.displayLock();
    if ( desc.complex_mat ) {
        const auto& hd = desc.complex_mat->getDisplayData();
        blit<Type::complex>( p, hd.data(), hd.size(), cp, /*append_history=*/true );
    } else if ( desc.real_mat ) {
        const auto& hd = desc.real_mat->getDisplayData();
        blit<Type::real>( p, hd.data(), hd.size(), cp, /*append_history=*/true );
    }
}

void PanelManager::refreshResultIfDirty( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.is_result || !p.result_dirty ) return;
    p.result_dirty = false;

    // The retained buffer — not the live grid — defines this panel's geometry.
    // After a relaunch at a different --N the image may have been sized for a
    // different run, so pin it to what was actually captured.
    if ( p.result_N_c <= 0 || p.result_N_r <= 0 ) return;
    if ( p.image.width != p.result_N_c || p.image.height != p.result_N_r )
        p.image.init( p.result_N_c, p.result_N_r );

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
    // Guard the flat r*W+c indexing below against a buffer that is shorter than
    // the image grid (an unallocated mirror, or a retained buffer that does not
    // match this panel's image).
    if ( !data || count < (std::size_t)W * (std::size_t)H ) return;

    // Subsampling stride - shared between 2D image and 3D surface modes
    const int stride = std::max( 1, p.subsample_3d );
    const int cols_s = ( W + stride - 1 ) / stride;
    const int rows_s = ( H + stride - 1 ) / stride;

    const bool is_phase_mode = isPhase( p.display_mode );

    auto rawVal = [&]( int i ) -> double {
        if constexpr ( std::is_same_v<T, Type::complex> )
            return complexComponent( data[i], p.display_mode );
        else
            return (double)data[i];
    };
    auto displayVal = [&]( int i ) -> double {
        return displayValue( rawVal( i ), p.log_scale, is_phase_mode );
    };
    // Source index of the strided sample shown at display tile (ri, ci)
    auto sampleIdx = [&]( int ri, int ci ) -> int {
        return fftShiftIndex( std::min( ri * stride, H - 1 ), std::min( ci * stride, W - 1 ),
                              W, H, p.fft_shift );
    };

    // Determine colormap range (strided scan)
    const auto [vmin, vmax] = computeValueRange(
        (size_t)rows_s * cols_s,
        [&]( size_t i ) { return displayVal( sampleIdx( (int)( i / cols_s ), (int)( i % cols_s ) ) ); },
        { is_phase_mode, p.use_manual_range, p.manual_min, p.manual_max, p.log_scale } );

    // Update history with raw (non-log) values (strided scan)
    {
        double hmax = -std::numeric_limits<double>::max();
        double hmin =  std::numeric_limits<double>::max();
        for ( int ri = 0; ri < rows_s; ri++ ) {
            for ( int ci = 0; ci < cols_s; ci++ ) {
                double v = rawVal( sampleIdx( ri, ci ) );
                if ( v > hmax ) hmax = v;
                if ( v < hmin ) hmin = v;
            }
        }
        if ( append_history ) {
            p.hist_max.push_back( (float)hmax );
            p.hist_min.push_back( (float)hmin );
            trimFront( p.hist_max, MatrixPanel::kMaxHist );
            trimFront( p.hist_min, MatrixPanel::kMaxHist );
        } else {
            // Result re-render: this is the same instant in a new display mode,
            // not a new time sample. Leave the run's history series untouched
            // and publish the range separately for the readout and colorbar.
            p.result_vmin        = hmin;
            p.result_vmax        = hmax;
            p.result_range_valid = true;
        }
    }

    // Write colormap pixels - block-fill so each sampled value covers a stride×stride tile
    const double range = vmax - vmin;
    const double scale = ( range > 0.0 && std::isfinite( range ) ) ? 1.0 / range : 0.0; // guard degenerate manual range
    for ( int ri = 0; ri < rows_s; ri++ ) {
        const int row0 = ri * stride;
        const int row1 = std::min( row0 + stride, H );
        for ( int ci = 0; ci < cols_s; ci++ ) {
            const int col0 = ci * stride;
            const int col1 = std::min( col0 + stride, W );
            const double t  = ( displayVal( sampleIdx( ri, ci ) ) - vmin ) * scale;
            const double tc = std::max( 0.0, std::min( 1.0, t ) );
            auto& col = cp.getColor( tc );
            const sf::Color sfcol( col.r, col.g, col.b );
            for ( int r = row0; r < row1; r++ )
                for ( int c = col0; c < col1; c++ )
                    p.image.pix[r * W + c].color = sfcol;
        }
    }

    p.image.upload();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
