/**
 * @file panel_manager.cpp
 * @brief Panel creation, per-frame texture updates and the live/result blit paths.
 */

#ifdef SFML_RENDER

#include "gui/panels/panel_manager.hpp"

#include <algorithm>
#include <set>
#include <type_traits>
#include "solver/solver.hpp"
#include "system/patch_hierarchy.hpp"
#include "gui/render/zone_view.hpp"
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
    p.title         = label + "###view_" + std::to_string( id );
    p.saved_dock_id = ctx.dock.default_dock_id;
    p.subsample_3d  = std::max( 1, std::max( W, H ) / 200 );
    p.image.init( W, H, p.subsample_3d );
    p.needs_redraw = true;

    panels.push_back( std::move( p ) );
}

int PanelManager::queueResult( const std::string& label, std::vector<Type::complex>& complex_data,
                               std::vector<Type::real>& real_data, bool is_complex,
                               int N_c, int N_r, double L_x, double L_y, double t ) {
    if ( N_c <= 0 || N_r <= 0 ) return 0;
    if ( complex_data.empty() && real_data.empty() ) return 0;
    const int id = next_panel_id_++;
    pending_results_.push_back( { id, label, std::move( complex_data ), std::move( real_data ), is_complex, N_c, N_r, L_x, L_y, t } );
    return id;
}

void PanelManager::flushResults( GuiContext& ctx ) {
    if ( pending_results_.empty() ) return;
    std::vector<ResultPanelRequest> queued = std::move( pending_results_ );
    pending_results_.clear();
    for ( ResultPanelRequest& r : queued )
        (void)addResult( ctx, r.panel_id, r.label, std::move( r.complex_data ), std::move( r.real_data ),
                         r.is_complex, r.N_c, r.N_r, r.L_x, r.L_y, r.t );
}

int PanelManager::addResult( GuiContext& ctx, int panel_id, const std::string& label,
                             std::vector<Type::complex>&& complex_data,
                             std::vector<Type::real>&& real_data, bool is_complex,
                             int N_c, int N_r, double L_x, double L_y, double t ) {
    if ( N_c <= 0 || N_r <= 0 ) return 0;
    if ( complex_data.empty() && real_data.empty() ) return 0;

    const int id = panel_id;

    MatrixPanel p;
    p.selected      = -1;
    p.panel_id      = id;
    p.open          = true;
    p.title         = label + " [result]###view_" + std::to_string( id );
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
    p.title         = ctx.matrices[idx].label + "###view_" + std::to_string( state.panel_id );
    p.saved_dock_id = 0;
    p.subsample_3d  = std::max( 1, std::max( W, H ) / 200 );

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

void PanelManager::disambiguateTitles() {
    std::set<std::string> used;
    for ( auto& p : panels ) {
        const std::string base = stripImGuiId( p.title );
        if ( used.insert( base ).second ) continue;
        std::string name;
        for ( int n = 2; !used.insert( name = base + " (" + std::to_string( n ) + ")" ).second; ++n ) {}
        p.title = name + "###view_" + std::to_string( p.panel_id );
    }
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
    for ( auto& p : panels ) {
        if ( p.is_result || p.frozen || !p.needs_redraw || !p.visible ) continue;
        if ( !ctx.matrices.validIndex( p.selected ) ) { p.needs_redraw = false; continue; }
        const auto& desc = ctx.matrices[p.selected];
        if ( !desc.available ) { p.needs_redraw = false; continue; }
        p.needs_redraw = !blitLive( ctx, p, desc );
    }
}

void PanelManager::update( GuiContext& ctx, MatrixPanel& p ) {
    if ( p.is_result ) {
        refreshResultIfDirty( ctx, p );
        return;
    }
    if ( p.frozen ) return;
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    const auto& desc = ctx.matrices[p.selected];
    if ( !desc.available ) return;
    if ( !p.visible ) {
        p.needs_redraw = true;
        return;
    }

    const bool fresh_data = ( ctx.frame.mirror_serial != p.last_mirror_serial );
    if ( !fresh_data && !p.needs_redraw ) return;

    if ( fresh_data ) {
        p.last_mirror_serial = ctx.frame.mirror_serial;
        const int cadence    = std::max( 1, p.download_every );
        if ( p.download_counter++ % cadence != 0 && !p.needs_redraw ) return;
    }

    p.needs_redraw = false;
    if ( !blitLive( ctx, p, desc ) ) p.needs_redraw = true;
}

bool PanelManager::wantsLevelData() const {
    for ( const MatrixPanel& p : panels )
        if ( !p.is_result && !p.frozen && p.visible && p.view_mode == MatrixPanel::ViewMode::Image2D && p.show_fine_levels && !p.fft_shift )
            return true;
    return false;
}

bool PanelManager::blitLive( GuiContext& ctx, MatrixPanel& p, const MatrixDescriptor& desc ) {
    ColorPalette& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );

    DisplayGuard display_guard = ctx.solver_ctl.scopedDisplay();
    if ( !display_guard ) return false;
    const DisplayView v = desc.displayView();
    if ( v.cdata )
        p.scratch_complex.assign( v.cdata, v.cdata + v.size );
    else if ( v.rdata )
        p.scratch_real.assign( v.rdata, v.rdata + v.size );
    else
        return false;

    const Solver* solver = ctx.solverOrNull();
    const Zones::PatchHierarchy* hierarchy = solver && p.show_fine_levels && !p.fft_shift && v.cdata ? solver->zoneHierarchy() : nullptr;
    bool have_levels = hierarchy != nullptr;
    if ( hierarchy ) {
        const std::size_t serial = ctx.solver_ctl.threadState()->display_mirror_serial.load( std::memory_order_acquire );
        const int levels = int( hierarchy->levels().size() ) - 1;
        p.scratch_levels.resize( std::size_t( levels ) );
        for ( int l = 1; l <= levels; ++l ) {
            const auto* atlas = solver->levelDisplayData( l, desc.name, serial );
            if ( !atlas ) { have_levels = false; break; }
            p.scratch_levels[std::size_t( l - 1 )].assign( atlas->begin(), atlas->end() );
        }
    }
    display_guard.lock.unlock();

    double extra_min = std::numeric_limits<double>::infinity(), extra_max = -extra_min;
    if ( have_levels && !levelCoreRange( *hierarchy, p.scratch_levels, p.display_mode, extra_min, extra_max ) )
        extra_min = std::numeric_limits<double>::infinity(), extra_max = -extra_min;

    const BlitRange range = v.cdata ? blit<Type::complex>( p, p.scratch_complex.data(), p.scratch_complex.size(), cp, true, extra_min, extra_max )
                                    : blit<Type::real>( p, p.scratch_real.data(), p.scratch_real.size(), cp, true );
    if ( have_levels && range.valid )
        colorizeLevels( p, cp, *hierarchy, range );
    else if ( !p.level_images.empty() ) {
        p.level_images.clear();
        p.scratch_levels.clear();
    }
    return true;
}

void PanelManager::colorizeLevels( MatrixPanel& p, ColorPalette& cp, const Zones::PatchHierarchy& hierarchy, const BlitRange& range ) {
    BlitOptions opt;
    opt.display_mode = p.display_mode;
    opt.log_scale    = p.log_scale;
    p.level_images.resize( hierarchy.levels().size() - 1 );
    for ( std::size_t l = 1; l < hierarchy.levels().size(); ++l ) {
        const Zones::LevelAtlas& atlas = hierarchy.levels()[l];
        PixelImage& img = p.level_images[l - 1];
        if ( !img.tex || img.width != atlas.width || img.height != atlas.height || img.stride != 1 ) img.init( atlas.width, atlas.height, 1 );
        pixelColorize<Type::complex>( img, p.scratch_levels[l - 1].data(), opt, cp, range.vmin, range.vmax );
    }
}

void PanelManager::refreshResultIfDirty( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.is_result || !p.result_dirty ) return;
    p.result_dirty = false;

    if ( p.result_N_c <= 0 || p.result_N_r <= 0 ) return;
    const int stride = std::max( 1, p.subsample_3d );
    if ( p.image.width != p.result_N_c || p.image.height != p.result_N_r || p.image.stride != stride )
        p.image.init( p.result_N_c, p.result_N_r, stride );

    ColorPalette& cp = ctx.colormaps.resolve( p.colormap_idx, isPhase( p.display_mode ) );
    if ( p.result_is_complex )
        blit<Type::complex>( p, p.result_complex.data(), p.result_complex.size(), cp,
                             false );
    else
        blit<Type::real>( p, p.result_real.data(), p.result_real.size(), cp,
                          false );
}

std::size_t PanelManager::retainedResultBytes() const {
    std::size_t total = 0;
    for ( const auto& p : panels )
        total += p.retainedBytes();
    return total;
}

template <typename T>
BlitRange PanelManager::blit( MatrixPanel& p, const T* data, std::size_t count, ColorPalette& cp,
                              bool append_history, double extra_raw_min, double extra_raw_max ) {
    const int W = p.image.width, H = p.image.height;
    if ( W == 0 || H == 0 ) return {};
    if ( !data || count < (std::size_t)W * (std::size_t)H ) return {};

    BlitOptions opt;
    opt.display_mode     = p.display_mode;
    opt.log_scale        = p.log_scale;
    opt.fft_shift        = p.fft_shift;
    opt.use_manual_range = p.use_manual_range;
    opt.manual_min       = p.manual_min;
    opt.manual_max       = p.manual_max;
    opt.stride           = std::max( 1, p.subsample_3d );
    opt.extra_raw_min    = extra_raw_min;
    opt.extra_raw_max    = extra_raw_max;

    const BlitRange r = pixelBlit<T>( p.image, data, count, opt, cp );
    if ( !r.valid ) return r;

    if ( append_history ) {
        p.hist_max.push_back( (float)r.raw_max );
        p.hist_min.push_back( (float)r.raw_min );
        trimFront( p.hist_max, MatrixPanel::kMaxHist );
        trimFront( p.hist_min, MatrixPanel::kMaxHist );
    } else {
        p.result_vmin        = r.raw_min;
        p.result_vmax        = r.raw_max;
        p.result_range_valid = true;
    }
    return r;
}

}

#endif
