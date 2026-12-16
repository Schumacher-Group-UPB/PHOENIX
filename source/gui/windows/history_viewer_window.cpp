/**
 * @file history_viewer_window.cpp
 * @brief Browses exported history frames and shows one in a matrix panel.
 */

#ifdef SFML_RENDER

#include "gui/widgets/kit.hpp"
#include "gui/windows/history_viewer_window.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include "imgui.h"
#include "imspinner.h"
#include "misc/matrix_io.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::Gui {

void HistoryViewerWindow::setFrame( const HistoryFrame& f, const std::vector<Type::complex>& data ) {
    loaded_ = f;

    frame_panel_.selected          = -1;
    frame_panel_.is_result         = true;
    frame_panel_.result_is_complex = true;
    frame_panel_.result_complex    = data;
    frame_panel_.result_N_c        = f.Nc;
    frame_panel_.result_N_r        = f.Nr;
    frame_panel_.result_L_x        = (float)f.Lx;
    frame_panel_.result_L_y        = (float)f.Ly;
    frame_panel_.result_t          = f.t;
    char tbuf[128];
    std::snprintf( tbuf, sizeof( tbuf ), "history_%s_t%.4f##histview", f.key.c_str(), f.t );
    frame_panel_.title = tbuf;
    frame_panel_.result_dirty = true;
}

void HistoryViewerWindow::resetFrame( bool keep_request ) {
    loaded_ = {};
    frame_panel_.result_complex.clear();
    frame_panel_.result_real.clear();
    frame_panel_.result_N_c = frame_panel_.result_N_r = 0;
    frame_panel_.result_range_valid = false;
    frame_panel_.result_dirty = true;
    if ( keep_request ) return;
    pending_       = {};
    pending_frame_ = {};
}

void HistoryViewerWindow::exportPng( GuiContext& ctx ) {
    if ( !frame_panel_.image.valid() ) {
        status_ = "ERROR: no frame to export";
        return;
    }
    auto& sys = ctx.system();
    const std::string path = uniqueExportPath(
        exportDir( sys, ExportKind::Screenshot ),
        exportFileName( "history", loaded_.key, (double)loaded_.t, "frame", "png" ) );
    status_ = frame_panel_.image.tex->copyToImage().saveToFile( path )
        ? ( "Saved: " + path )
        : ( "ERROR: could not write " + path );
}

void HistoryViewerWindow::deleteFrame( GuiContext& ctx ) {
    auto& sys = ctx.system();
    const HistoryFrame* f = index_.frameAt( key_, frame_idx_ );
    if ( !f ) return;

    const double target_t = f->t;
    int removed = 0;
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.filehandler.waitForCompletion();
        for ( const auto& fr : index_.frames() ) {
            if ( fr.t != target_t ) continue;
            std::error_code ec;
            if ( std::filesystem::remove( fr.path, ec ) && !ec ) ++removed;
        }
        sys.filehandler.clearMatrixCache();
    }
    char buf[96];
    std::snprintf( buf, sizeof( buf ), "Deleted %d file(s) at t=%.4f ps", removed, target_t );
    status_ = buf;
    frame_idx_ = std::max( 0, frame_idx_ - 1 );
    resetFrame( false );
    last_frame_idx_ = frame_idx_;
    dirty_     = true;
}

void HistoryViewerWindow::deleteAll( GuiContext& ctx ) {
    auto& sys = ctx.system();
    const std::string dir = sys.filehandler.historyOutputDir();
    int removed = 0;
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.filehandler.waitForCompletion();
        std::error_code ec;
        for ( std::filesystem::directory_iterator it( dir, ec ), end; !ec && it != end; it.increment( ec ) ) {
            const auto& p = it->path();
            const std::string ext = PHOENIX::Str::toLower( p.extension().string() );
            if ( it->is_regular_file( ec ) && ( ext == ".txt" || ext == ".npy" || ext == ".ash" ) ) {
                if ( std::filesystem::remove( p, ec ) && !ec ) ++removed;
            }
        }
        sys.filehandler.clearMatrixCache();
    }
    status_ = "Deleted " + std::to_string( removed ) + " history file(s)";
    key_.clear();
    frame_idx_ = 0;
    resetFrame( false );
    last_frame_idx_ = -1;
    confirm_delete_all_ = false;
    dirty_     = true;
}

void HistoryViewerWindow::rescanIfDirty( GuiContext& ctx ) {
    auto& sys = ctx.system();

    const std::string dir = sys.filehandler.historyOutputDir();
    if ( dir != dir_ ) {
        dir_ = dir;
        dirty_ = true;
    }
    if ( !dirty_ ) return;

    const int n = index_.scan( dir, sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy );
    dirty_ = false;
    status_ = std::to_string( n ) + " frames from " + dir;
    const auto keys = index_.keys();
    if ( !keys.empty() && ( key_.empty() || std::find( keys.begin(), keys.end(), key_ ) == keys.end() ) )
        key_ = keys.front();
    frame_idx_ = 0;
    resetFrame( false );
    last_frame_idx_ = -1;
}

void HistoryViewerWindow::renderSourcePopover( const std::vector<std::string>& keys ) {
    int ki = 0;
    for ( int i = 0; i < (int)keys.size(); ++i )
        if ( keys[i] == key_ ) { ki = i; break; }
    std::vector<const char*> kn;
    for ( auto& k : keys ) kn.push_back( k.c_str() );
    ImGui::SetNextItemWidth( Layout::fieldXl() );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Key" );
    ImGui::SameLine();
    if ( choice( "##hview_key", kn.data(), (int)kn.size(), ki, Layout::fieldXl() ) ) {
        key_ = keys[ki];
        frame_idx_ = 0;
        resetFrame( false );
        last_frame_idx_ = -1;
    }
    attachTooltip( "Which history matrix (key) to browse" );
    ImGui::SameLine();
    if ( ghostButton( "Rescan##hview" ) ) dirty_ = true;
    attachTooltip( "Re-scan the output directory for new history files" );
    ImGui::SameLine();
    if ( dangerButton( "Delete All##hview" ) ) confirm_delete_all_ = true;
    attachTooltip( "Delete ALL history matrix files in this batch folder" );
}

void HistoryViewerWindow::renderPlaybackPopover( GuiContext& ctx ) {
    if ( accentButton( playing_ ? "Stop##hplay" : "Play##hplay" ) )
        playing_ = !playing_;
    attachTooltip( "Play the frame timeline at the fps below" );
    ImGui::SameLine();
    if ( ghostButton( ICON_FLOPPY "  Export PNG##hview" ) ) exportPng( ctx );
    ImGui::SameLine();
    if ( dangerButton( "Delete##hview" ) ) deleteFrame( ctx );
    attachTooltip( "Delete this snapshot (all matrices at this time) from disk" );
    ImGui::SameLine();
    if ( inlineFloat( "fps", "##hview_fps", &playback_fps_, Layout::fieldSm(), "%.1f" ) )
        playback_fps_ = std::clamp( playback_fps_, 0.2f, 120.f );
    attachTooltip( "Playback speed in frames per second (drag to change, double-click to type)" );
}

void HistoryViewerWindow::renderCachePopover( GuiContext& ctx ) {
    auto& sys = ctx.system();
    char buf[64];
    const std::size_t mb  = sys.filehandler.matrixCacheBytes() >> 20;
    const std::size_t lim = sys.filehandler.matrixCacheLimit() >> 20;
    std::snprintf( buf, sizeof( buf ), "cache: %zu MB / %zu MB", mb, lim );
    ImGui::TextDisabled( "%s", buf );
    ImGui::SameLine();
    if ( ghostButton( "Clear cache##hview" ) )
        sys.filehandler.clearMatrixCache();
    attachTooltip( "Drop the cached history frames (they reload from disk on demand)" );
    ImGui::SameLine();
    int limit_mb = (int)( sys.filehandler.matrixCacheLimit() >> 20 );
    if ( inlineInt( "MB", "##hview_cache", &limit_mb, 0, 16384, Layout::fieldSm() ) && limit_mb > 0 )
        sys.filehandler.setMatrixCacheLimit( (std::size_t)limit_mb << 20 );
    attachTooltip( "Cache memory budget in MB (drag to change, double-click to type)" );
}

void HistoryViewerWindow::renderFrameSlider( int n ) {
    const HistoryFrame* cur = index_.frameAt( key_, frame_idx_ );
    char tlabel[64];
    std::snprintf( tlabel, sizeof( tlabel ), "t = %.4f ps   [%d/%d]",
                   cur ? (double)cur->t : 0.0, frame_idx_ + 1, n );
    ImGui::SetNextItemWidth( -1.f );
    (void)ImGui::SliderInt( "##hview_t", &frame_idx_, 0, n - 1, tlabel );
}

void HistoryViewerWindow::renderDeleteAllConfirm( GuiContext& ctx ) {
    if ( !confirm_delete_all_ ) return;
    ImGui::OpenPopup( "Delete All History##hview" );
    const ConfirmResult res = renderConfirmBox(
        "Delete All History##hview",
        "Delete ALL history matrix files in this batch folder?\nThis cannot be undone." );
    if ( res == ConfirmResult::Confirmed )
        deleteAll( ctx );
    else if ( res == ConfirmResult::Cancelled )
        confirm_delete_all_ = false;
}

void HistoryViewerWindow::advancePlayback( int n ) {
    if ( !playing_ || n <= 1 ) return;
    play_timer_ += ImGui::GetIO().DeltaTime;
    const double interval = 1.0 / (double)std::max( 0.2f, playback_fps_ );
    if ( play_timer_ >= interval ) {
        play_timer_ -= interval;
        frame_idx_ = ( frame_idx_ + 1 ) % n;
    }
}

void HistoryViewerWindow::pollFrameLoad( GuiContext& ctx, const HistoryFrame& f ) {
    if ( pending_.valid() && pending_.wait_for( std::chrono::seconds( 0 ) ) == std::future_status::ready ) {
        auto result = pending_.get();
        pending_ = {};
        if ( result && result->ok ) {
            setFrame( pending_frame_, result->data );
        } else {
            resetFrame( true );
            status_ = "ERROR: could not load " + pending_frame_.path;
        }
    }
    if ( loaded_.path != f.path && pending_frame_.path != f.path ) {
        pending_frame_ = f;
        pending_ = index_.requestFrame( ctx.system().filehandler, f );
    }
}

void HistoryViewerWindow::prefetchNeighbours( GuiContext& ctx, int n ) {
    const int delta = frame_idx_ - last_frame_idx_;
    last_frame_idx_ = frame_idx_;
    std::vector<const HistoryFrame*> prefetch;
    const auto maybe = [&]( int idx ) {
        if ( idx < 0 || idx >= n ) return;
        prefetch.push_back( index_.frameAt( key_, idx ) );
    };
    if ( delta > 0 ) {
        maybe( frame_idx_ + 1 );
        maybe( frame_idx_ + 2 );
    } else if ( delta < 0 ) {
        maybe( frame_idx_ - 1 );
        maybe( frame_idx_ - 2 );
    } else {
        maybe( frame_idx_ - 1 );
        maybe( frame_idx_ + 1 );
    }
    index_.prefetchFrames( ctx.system().filehandler, prefetch );
}

void HistoryViewerWindow::renderFramePanel( GuiContext& ctx, int n, bool loading ) {
    if ( loading ) {
        ctx.notifyCaptureBusy();
        loading_spinner_ -= 0.07f;
        ImSpinner::SpinnerDots( "##history_loading", &loading_spinner_, 8.f, 3.f,
                                ImColor( Theme::success() ), 2.5f, 8 );
        ImGui::SameLine();
        ImGui::TextDisabled( "loading frame %d/%d...", frame_idx_ + 1, n );
    }

    if ( loaded_.Nc > 0 && loaded_.Nr > 0 ) {
        ImGui::TextDisabled( "%d x %d cells, %s x %s, cell %s", loaded_.Nc, loaded_.Nr,
                             formatValue( loaded_.Lx, Unit::Kind::Length ).c_str(),
                             formatValue( loaded_.Ly, Unit::Kind::Length ).c_str(),
                             formatValue( loaded_.dx, Unit::Kind::Length ).c_str() );
        renderMatrixPanelBody( ctx, frame_panel_ );
    } else {
        ImGui::TextDisabled( loading ? "Loading frame..." : "Select a frame to display." );
    }
}

void HistoryViewerWindow::renderBody( GuiContext& ctx ) {
    rescanIfDirty( ctx );

    const auto keys = index_.keys();
    if ( keys.empty() ) {
        if ( emptyState( ICON_DATABASE,
                         "No recorded frames yet. Switch on Output history matrix in the Record tab (or run with "
                         "--process output matrices) and let the run advance; frames appear in the matrices folder of the run.",
                         "Rescan##hview_empty", dir_.c_str() ) )
            dirty_ = true;
        return;
    }

    const int n = index_.frameCount( key_ );
    if ( n > 0 ) frame_idx_ = std::clamp( frame_idx_, 0, n - 1 );

    windowToolbarBegin();
    toolbarPopover( "source", ICON_DATABASE, "Frames", [&]() { renderSourcePopover( keys ); } );
    if ( n > 0 ) toolbarPopover( "playback", ICON_CHART_LINE, "Playback", [&]() { renderPlaybackPopover( ctx ); } );
    toolbarPopover( "cache", ICON_DATABASE, "Cache", [&]() { renderCachePopover( ctx ); } );
    windowToolbarEnd();

    if ( n > 0 ) renderFrameSlider( n );
    renderDeleteAllConfirm( ctx );
    advancePlayback( n );

    const HistoryFrame* f = n > 0 ? index_.frameAt( key_, frame_idx_ ) : nullptr;
    if ( f ) pollFrameLoad( ctx, *f );

    const bool loading = pending_.valid() &&
                         pending_.wait_for( std::chrono::seconds( 0 ) ) != std::future_status::ready;
    if ( f ) prefetchNeighbours( ctx, n );

    if ( !status_.empty() )
        ImGui::TextDisabled( "%s", status_.c_str() );

    renderFramePanel( ctx, n, loading );
}

}

#endif
