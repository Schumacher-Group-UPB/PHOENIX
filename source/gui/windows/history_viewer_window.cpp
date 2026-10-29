#ifdef SFML_RENDER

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

namespace PHOENIX::Gui {

void HistoryViewerWindow::setFrame( const HistoryFrame& f, const std::vector<Type::complex>& data ) {
    loaded_ = f;

    // Feed the frame into the embedded matrix panel as a result panel so the
    // 2D / 1D / 3D views, scales, colormaps and colorbars behave exactly as in
    // the Matrix View windows. result_dirty makes renderMatrixPanelBody re-blit
    // (and re-size its image to f.Nc x f.Nr) on the next call.
    frame_panel_.selected          = -1; // never bound to the live registry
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

void HistoryViewerWindow::exportPng( GuiContext& ctx ) {
    // Save the currently displayed frame. The embedded panel colourises the
    // frame into frame_panel_.image; save that texture to the output folder.
    if ( !frame_panel_.image.valid() ) {
        status_ = "ERROR: no frame to export";
        return;
    }
    auto& sys = ctx.system();
    const std::string path = uniqueExportPath(
        exportDir( sys, ExportKind::Screenshot ),
        exportFileName( "history", loaded_.key, (double)loaded_.t, "frame", "png" ) );
    status_ = frame_panel_.image.tex->getTexture().copyToImage().saveToFile( path )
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
        // Park the solver and drain the async write queue so no file is locked
        // by an in-flight write while we delete (Windows would refuse the remove).
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.filehandler.waitForCompletion();
        for ( const auto& fr : index_.frames() ) {
            if ( fr.t != target_t ) continue;
            std::error_code ec;
            if ( std::filesystem::remove( fr.path, ec ) && !ec ) ++removed;
        }
        // Drop the cache so a re-created file at the same path is not served stale.
        sys.filehandler.clearMatrixCache();
    }
    char buf[96];
    std::snprintf( buf, sizeof( buf ), "Deleted %d file(s) at t=%.4f ps", removed, target_t );
    status_ = buf;
    frame_idx_ = std::max( 0, frame_idx_ - 1 );
    loaded_    = {};
    frame_panel_.result_complex.clear();
    frame_panel_.result_real.clear();
    frame_panel_.result_N_c = frame_panel_.result_N_r = 0;
    frame_panel_.result_range_valid = false;
    frame_panel_.result_dirty = true;
    pending_   = {};
    pending_frame_ = {};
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
            const std::string ext = PHOENIX::Output::toLowerCopy( p.extension().string() );
            if ( it->is_regular_file( ec ) && ( ext == ".txt" || ext == ".npy" || ext == ".ash" ) ) {
                if ( std::filesystem::remove( p, ec ) && !ec ) ++removed;
            }
        }
        sys.filehandler.clearMatrixCache();
    }
    status_ = "Deleted " + std::to_string( removed ) + " history file(s)";
    key_.clear();
    frame_idx_ = 0;
    loaded_    = {};
    frame_panel_.result_complex.clear();
    frame_panel_.result_real.clear();
    frame_panel_.result_N_c = frame_panel_.result_N_r = 0;
    frame_panel_.result_range_valid = false;
    frame_panel_.result_dirty = true;
    pending_   = {};
    pending_frame_ = {};
    last_frame_idx_ = -1;
    confirm_delete_all_ = false;
    dirty_     = true;
}

void HistoryViewerWindow::renderBody( GuiContext& ctx ) {
    auto& sys = ctx.system();

    const std::string dir = sys.filehandler.historyOutputDir();
    if ( dir != dir_ ) {
        dir_ = dir;
        dirty_ = true;
    }
    if ( dirty_ ) {
        const int n = index_.scan( dir, sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy );
        dirty_ = false;
        status_ = std::to_string( n ) + " frames from " + dir;
        const auto keys = index_.keys();
        if ( !keys.empty() && ( key_.empty() || std::find( keys.begin(), keys.end(), key_ ) == keys.end() ) )
            key_ = keys.front();
        frame_idx_ = 0;
        loaded_    = {};
        frame_panel_.result_complex.clear();
        frame_panel_.result_real.clear();
        frame_panel_.result_N_c = frame_panel_.result_N_r = 0;
        frame_panel_.result_range_valid = false;
        frame_panel_.result_dirty = true;
        pending_   = {};
        pending_frame_ = {};
        last_frame_idx_ = -1;
    }

    const auto keys = index_.keys();
    if ( keys.empty() ) {
        ImGui::TextWrapped( "No history matrices found in '%s'.\n\n"
                            "Enable \"Output History Matrix\" (Parameters -> Output) and run the "
                            "simulation; files appear in the matrices/<batch>/ subfolder.", dir.c_str() );
        return;
    }

    const int n = index_.frameCount( key_ );
    if ( n > 0 ) frame_idx_ = std::clamp( frame_idx_, 0, n - 1 );

    // --- group bodies (shared by the bubble/card toolbar) -------------------
    auto body_source = [&]() {
        int ki = 0;
        for ( int i = 0; i < (int)keys.size(); ++i )
            if ( keys[i] == key_ ) { ki = i; break; }
        std::vector<const char*> kn;
        for ( auto& k : keys ) kn.push_back( k.c_str() );
        ImGui::SetNextItemWidth( 200.f );
        if ( ImGui::Combo( "Key##hview", &ki, kn.data(), (int)kn.size() ) ) {
            key_ = keys[ki];
            frame_idx_ = 0;
            loaded_ = {};
            frame_panel_.result_complex.clear();
            frame_panel_.result_real.clear();
            frame_panel_.result_N_c = frame_panel_.result_N_r = 0;
            frame_panel_.result_range_valid = false;
            frame_panel_.result_dirty = true;
            pending_ = {};
            pending_frame_ = {};
            last_frame_idx_ = -1;
        }
        attachTooltip( "Which history matrix (key) to browse" );
        ImGui::SameLine();
        if ( ghostButton( "Rescan##hview" ) ) dirty_ = true;
        attachTooltip( "Re-scan the output directory for new history files" );
        ImGui::SameLine();
        if ( dangerButton( "Delete All##hview" ) ) confirm_delete_all_ = true;
        attachTooltip( "Delete ALL history matrix files in this batch folder" );
    };

    auto body_playback = [&]() {
        if ( accentButton( playing_ ? "Stop##hplay" : "Play##hplay" ) )
            playing_ = !playing_;
        attachTooltip( "Play the frame timeline at the fps below" );
        ImGui::SameLine();
        if ( ghostButton( ICON_FLOPPY "  Export PNG##hview" ) ) exportPng( ctx );
        ImGui::SameLine();
        if ( dangerButton( "Delete##hview" ) ) deleteFrame( ctx );
        attachTooltip( "Delete this snapshot (all matrices at this time) from disk" );
        ImGui::SameLine();
        if ( inlineFloat( "fps", "##hview_fps", &playback_fps_, 90.f, "%.1f" ) )
            playback_fps_ = std::clamp( playback_fps_, 0.2f, 120.f );
        attachTooltip( "Playback speed in frames per second (drag to change, double-click to type)" );
    };

    auto body_cache = [&]() {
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
        if ( inlineInt( "MB", "##hview_cache", &limit_mb, 0, 16384, 90.f ) && limit_mb > 0 )
            sys.filehandler.setMatrixCacheLimit( (std::size_t)limit_mb << 20 );
        attachTooltip( "Cache memory budget in MB (drag to change, double-click to type)" );
    };

    // --- toolbar: one flow of bubble/card items (matches the Matrix View) ---
    // A collapsed group is a bubble; an expanded group is its card in the same
    // slot, so opening one only shifts the others. The card's ✕ collapses it.
    toolbarBubbleBarBegin( ToolbarExpandMode::InlineOriginal );
    auto item = [&]( const char* name, bool* flag, const char* icon, const char* label, auto&& body ) {
        if ( !*flag ) {
            if ( toolbarBubble( icon, label ) ) *flag = true;
        } else {
            toolbarCard( icon, name );
            body();
            if ( toolbarCardEnd() ) *flag = false;
        }
    };
    item( "Source", &card_source_, ICON_DATABASE, "Source##bb_src", body_source );
    if ( n > 0 ) item( "Playback", &card_playback_, ICON_CHART_LINE, "Playback##bb_play", body_playback );
    item( "Cache", &card_cache_, ICON_DATABASE, "Cache##bb_cache", body_cache );
    toolbarBubbleBarEnd();

    // Frame scrubber stays below the toolbar: it is navigation, not a setting.
    if ( n > 0 ) {
        const HistoryFrame* cur = index_.frameAt( key_, frame_idx_ );
        char tlabel[64];
        std::snprintf( tlabel, sizeof( tlabel ), "t = %.4f ps   [%d/%d]",
                       cur ? (double)cur->t : 0.0, frame_idx_ + 1, n );
        ImGui::SetNextItemWidth( -1.f );
        // The non-blocking load block below picks the new frame up.
        (void)ImGui::SliderInt( "##hview_t", &frame_idx_, 0, n - 1, tlabel );
    }

    if ( confirm_delete_all_ ) {
        ImGui::OpenPopup( "Delete All History##hview" );
        const ConfirmResult res = renderConfirmBox(
            "Delete All History##hview",
            "Delete ALL history matrix files in this batch folder?\nThis cannot be undone." );
        if ( res == ConfirmResult::Confirmed )
            deleteAll( ctx ); // clears confirm_delete_all_
        else if ( res == ConfirmResult::Cancelled )
            confirm_delete_all_ = false;
    }

    if ( playing_ && n > 1 ) {
        play_timer_ += ImGui::GetIO().DeltaTime;
        const double interval = 1.0 / (double)std::max( 0.2f, playback_fps_ );
        if ( play_timer_ >= interval ) {
            play_timer_ -= interval;
            frame_idx_ = ( frame_idx_ + 1 ) % n;
        }
    }

    // Never wait()/get() on a non-ready future: the last loaded frame keeps
    // rendering while the read is outstanding (see the loading indicator).
    const HistoryFrame* f = n > 0 ? index_.frameAt( key_, frame_idx_ ) : nullptr;
    if ( f ) {
        if ( pending_.valid() && pending_.wait_for( std::chrono::seconds( 0 ) ) == std::future_status::ready ) {
            auto result = pending_.get();
            pending_ = {};
            if ( result && result->ok ) {
                setFrame( pending_frame_, result->data );
            } else {
                loaded_ = {};
                frame_panel_.result_complex.clear();
                frame_panel_.result_real.clear();
                frame_panel_.result_N_c = frame_panel_.result_N_r = 0;
                frame_panel_.result_range_valid = false;
                frame_panel_.result_dirty = true;
                // Keep pending_frame_ = the failed frame so the request below
                // does not re-read a broken file every frame; navigating away
                // and back (or a Rescan, which clears pending_frame_) retries.
                status_ = "ERROR: could not load " + pending_frame_.path;
            }
        }
        // Kick off a read when the selection is neither loaded nor in flight.
        if ( loaded_.path != f->path && pending_frame_.path != f->path ) {
            pending_frame_ = *f;
            pending_ = index_.requestFrame( sys.filehandler, *f );
        }
    }

    const bool loading = pending_.valid() &&
                         pending_.wait_for( std::chrono::seconds( 0 ) ) != std::future_status::ready;

    // Prefetch the neighbours in the current scroll direction (idx+1, idx+2
    // forward, idx-1, idx-2 back, idx±1 stationary), so advancing one frame at
    // a time is instant after the first couple. Only for the current key.
    if ( f ) {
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
        index_.prefetchFrames( sys.filehandler, prefetch );
    }

    if ( loading ) {
        loading_spinner_ -= 0.07f;
        ImSpinner::SpinnerDots( "##history_loading", &loading_spinner_, 8.f, 3.f,
                                ImColor( Theme::success() ), 2.5f, 8 );
        ImGui::SameLine();
        ImGui::TextDisabled( "loading frame %d/%d...", frame_idx_ + 1, n );
    }

    // A full MatrixPanel body (2D / 1D / 3D + scales + colormaps + colorbars),
    // exactly like the Matrix View windows.
    if ( loaded_.Nc > 0 && loaded_.Nr > 0 ) {
        ImGui::TextDisabled( "%dx%d  Lx=%.3f Ly=%.3f  dx=%.5f dy=%.5f",
                             loaded_.Nc, loaded_.Nr,
                             loaded_.Lx, loaded_.Ly, loaded_.dx, loaded_.dy );
        renderMatrixPanelBody( ctx, frame_panel_ );
    } else {
        ImGui::TextDisabled( loading ? "Loading frame..." : "Select a frame to display." );
    }

    if ( !status_.empty() )
        ImGui::TextDisabled( "%s", status_.c_str() );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER


