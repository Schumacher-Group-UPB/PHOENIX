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
    const int W = static_cast<int>( ctx.solver.system.p.N_c );
    const int H = static_cast<int>( ctx.solver.system.p.N_r );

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

    const int W = static_cast<int>( ctx.solver.system.p.N_c );
    const int H = static_cast<int>( ctx.solver.system.p.N_r );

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
    if ( p.frozen ) return; // panel is frozen — skip all updates
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    const auto& desc = ctx.matrices[p.selected];
    if ( !desc.available ) return;

    // Download cadence: skip unless counter hits the threshold
    const int cadence = std::max( 1, p.download_every );
    if ( p.download_counter++ % cadence != 0 ) return;

    ColorPalette& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );

    auto lock = ctx.solver_ctl.displayLock();
    if ( desc.complex_mat )
        blit<Type::complex>( p, desc, cp );
    else if ( desc.real_mat )
        blit<Type::real>( p, desc, cp );
}

template <typename T>
void PanelManager::blit( MatrixPanel& p, const MatrixDescriptor& desc, ColorPalette& cp ) {
    const int W = p.image.width, H = p.image.height;
    if ( W == 0 || H == 0 ) return;

    // Use getHostData() instead of getHostPtr() to avoid the implicit
    // deviceToHostSync() that getHostPtr() triggers when host_is_ahead==false.
    // We only ever read host_data here under display_mutex; the solver writes
    // it only under the same mutex via syncDisplayMatrices(). No implicit GPU
    // transfer is needed or safe from the GUI thread.
    const T* data = nullptr;
    if constexpr ( std::is_same_v<T, Type::complex> ) {
        if ( !desc.complex_mat ) return;
        const auto& hd = desc.complex_mat->getHostData();
        if ( hd.empty() ) return;
        data = hd.data();
    } else {
        if ( !desc.real_mat ) return;
        const auto& hd = desc.real_mat->getHostData();
        if ( hd.empty() ) return;
        data = hd.data();
    }
    if ( !data ) return;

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
        p.hist_max.push_back( (float)hmax );
        p.hist_min.push_back( (float)hmin );
        trimFront( p.hist_max, MatrixPanel::kMaxHist );
        trimFront( p.hist_min, MatrixPanel::kMaxHist );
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
