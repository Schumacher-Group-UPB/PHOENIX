#ifdef SFML_RENDER

#include "gui/windows/history_viewer_window.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include "imgui.h"
#include "imspinner.h"
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {
constexpr int kPreviewMax = 512; // downsample cap per axis for the display texture
} // namespace

void HistoryViewerWindow::rebuildPreview( GuiContext& ctx ) {
    if ( data_.empty() || loaded_.Nc <= 0 || loaded_.Nr <= 0 ) return;

    const int W = std::min( loaded_.Nc, kPreviewMax );
    const int H = std::min( loaded_.Nr, kPreviewMax );
    image_.init( W, H );

    const bool is_phase = isPhase( display_mode_ );
    ColorPalette& cp = ctx.colormaps.resolve( colormap_idx_, is_phase );

    const auto valAt = [&]( size_t i ) {
        return displayValue( complexComponent( data_[i], display_mode_ ), log_scale_, is_phase );
    };
    const auto [vmin, vmax] = computeValueRange( data_.size(), valAt,
                                                 RangeOptions{ is_phase, false, 0.0, 0.0, log_scale_ } );

    for ( int r = 0; r < H; r++ ) {
        const size_t sr = (size_t)r * loaded_.Nr / H;
        for ( int c = 0; c < W; c++ ) {
            const size_t sc = (size_t)c * loaded_.Nc / W;
            const double v = valAt( sr * (size_t)loaded_.Nc + sc );
            const double t = std::clamp( ( v - vmin ) / ( vmax - vmin ), 0.0, 1.0 );
            ColorPalette::Color& col = cp.getColor( t );
            image_.pix[r * W + c] = sf::Vertex( sf::Vector2f( c + 0.5f, r + 0.5f ),
                                                sf::Color( col.r, col.g, col.b ) );
        }
    }
    image_.upload();
}

void HistoryViewerWindow::exportPng( GuiContext& ctx ) {
    if ( !image_.valid() ) return;
    auto& sys = ctx.system();
    char fname[256];
    std::snprintf( fname, sizeof( fname ), "history_%s_%.4f.png", loaded_.key.c_str(), (double)loaded_.t );
    const std::string path = sys.filehandler.outputPath + fname;
    status_ = image_.tex->getTexture().copyToImage().saveToFile( path )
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
            if ( it->is_regular_file( ec ) && p.extension() == ".txt" ) {
                if ( std::filesystem::remove( p, ec ) && !ec ) ++removed;
            }
        }
        sys.filehandler.clearMatrixCache();
    }
    status_ = "Deleted " + std::to_string( removed ) + " history file(s)";
    key_.clear();
    frame_idx_ = 0;
    loaded_    = {};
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
        const int n = index_.scan( dir );
        dirty_ = false;
        status_ = std::to_string( n ) + " frames from " + dir;
        const auto keys = index_.keys();
        if ( !keys.empty() && ( key_.empty() || std::find( keys.begin(), keys.end(), key_ ) == keys.end() ) )
            key_ = keys.front();
        frame_idx_ = 0;
        loaded_    = {};
        pending_   = {};
        pending_frame_ = {};
        last_frame_idx_ = -1;
    }

    const auto keys = index_.keys();
    if ( keys.empty() ) {
        ImGui::TextWrapped( "No history matrices found in '%s'.\n\n"
                            "Enable \"Output History Matrix\" (Parameters -> Output) and run the "
                            "simulation; files appear in the timeoutput subfolder.", dir.c_str() );
        return;
    }

    // ---- Controls: key | rescan | display mode | colormap ----
    {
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
            pending_ = {};
            pending_frame_ = {};
            last_frame_idx_ = -1;
        }
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Rescan##hview" ) ) dirty_ = true;
        attachTooltip( "Re-scan the output directory for new history files" );
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Delete All##hview" ) ) confirm_delete_all_ = true;
        attachTooltip( "Delete ALL history matrix files in the timeoutput folder" );

        ImGui::SameLine();
        int dm = (int)display_mode_;
        ImGui::SetNextItemWidth( 80.f ); // fixed width — the combo would otherwise fill the row
        if ( displayModeCombo( "##hview_dmode", dm ) ) {
            display_mode_ = (DisplayMode)dm;
            rebuildPreview( ctx ); // data_ is still valid — no reload from disk needed
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 90.f );
        if ( ctx.colormaps.combo( "##hview_cmap", colormap_idx_ ) ) rebuildPreview( ctx );
        ImGui::SameLine();
        if ( ImGui::Checkbox( "Log##hview_log", &log_scale_ ) ) rebuildPreview( ctx );
        attachTooltip( "Display values on a log10 scale (same as the matrix panels)" );
    }

    // ---- Timeline: slider + play ----
    const int n = index_.frameCount( key_ );
    if ( n > 0 ) {
        frame_idx_ = std::clamp( frame_idx_, 0, n - 1 );
        const HistoryFrame* cur = index_.frameAt( key_, frame_idx_ );

        char tlabel[64];
        std::snprintf( tlabel, sizeof( tlabel ), "t = %.4f ps   [%d/%d]",
                       cur ? (double)cur->t : 0.0, frame_idx_ + 1, n );
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::SliderInt( "##hview_t", &frame_idx_, 0, n - 1, tlabel ) ) {
            // The non-blocking load block below picks the new frame up.
        }

        // Buttons on their own row (a SameLine after a full-width slider would
        // push them past the window edge).
        if ( ImGui::SmallButton( playing_ ? "Stop##hplay" : "Play##hplay" ) )
            playing_ = !playing_;
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Export PNG##hview" ) ) exportPng( ctx );
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Delete##hview" ) ) deleteFrame( ctx );
        attachTooltip( "Delete this snapshot (all matrices at this time) from disk" );
    }

    // ---- Matrix cache readout / control (subplan 06) ----
    {
        char buf[64];
        const std::size_t mb  = sys.filehandler.matrixCacheBytes() >> 20;
        const std::size_t lim = sys.filehandler.matrixCacheLimit() >> 20;
        std::snprintf( buf, sizeof( buf ), "cache: %zu MB / %zu MB", mb, lim );
        ImGui::TextDisabled( "%s", buf );
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Clear cache##hview" ) )
            sys.filehandler.clearMatrixCache();
        attachTooltip( "Drop the cached history frames (they reload from disk on demand)" );
        ImGui::SameLine();
        int limit_mb = (int)( sys.filehandler.matrixCacheLimit() >> 20 );
        ImGui::SetNextItemWidth( 64.f );
        if ( ImGui::InputInt( "MB##hview_cache", &limit_mb ) && limit_mb > 0 )
            sys.filehandler.setMatrixCacheLimit( (std::size_t)limit_mb << 20 );
        attachTooltip( "Cache memory budget in MB (a memory budget — plain input, not a drag)" );
    }

    // ---- "Delete All" confirmation ----
    if ( confirm_delete_all_ ) {
        ImGui::OpenPopup( "Delete All History##hview" );
        const ConfirmResult res = renderConfirmBox(
            "Delete All History##hview",
            "Delete ALL history matrix files in the timeoutput folder?\nThis cannot be undone." );
        if ( res == ConfirmResult::Confirmed )
            deleteAll( ctx ); // clears confirm_delete_all_
        else if ( res == ConfirmResult::Cancelled )
            confirm_delete_all_ = false;
    }

    // ---- Playback advance ----
    if ( playing_ && n > 1 ) {
        play_timer_ += ImGui::GetIO().DeltaTime;
        if ( play_timer_ > 0.25 ) {
            play_timer_ = 0.0;
            frame_idx_ = ( frame_idx_ + 1 ) % n;
        }
    }

    // ---- Non-blocking load of the selected frame ----
    // Never wait()/get() on a non-ready future: the previously loaded frame
    // keeps rendering while the read is outstanding (see the loading indicator).
    const HistoryFrame* f = n > 0 ? index_.frameAt( key_, frame_idx_ ) : nullptr;
    if ( f ) {
        // Consume a completed read.
        if ( pending_.valid() && pending_.wait_for( std::chrono::seconds( 0 ) ) == std::future_status::ready ) {
            auto result = pending_.get();
            pending_ = {};
            if ( result && result->ok ) {
                data_   = result->data;
                loaded_ = pending_frame_;
                rebuildPreview( ctx );
            } else {
                data_.clear();
                loaded_ = {};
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
                                ImColor( 0.35f, 0.75f, 0.45f ), 2.5f, 8 );
        ImGui::SameLine();
        ImGui::TextDisabled( "loading frame %d/%d...", frame_idx_ + 1, n );
    }

    if ( f )
        ImGui::TextDisabled( "%dx%d  Lx=%.3f Ly=%.3f  dx=%.5f dy=%.5f",
                             loaded_.Nc, loaded_.Nr,
                             loaded_.Lx, loaded_.Ly, loaded_.dx, loaded_.dy );

    if ( image_.valid() ) {
        const ImVec2 avail = ImGui::GetContentRegionAvail();
        const float aspect = (float)image_.width / (float)std::max( 1, image_.height );
        ImVec2 disp( avail.x, avail.x / aspect );
        if ( disp.y > avail.y ) disp = ImVec2( avail.y * aspect, avail.y );
        ImGui::Image( image_.imguiTextureId(), disp );
    }

    if ( !status_.empty() )
        ImGui::TextDisabled( "%s", status_.c_str() );

    // TODO: rebuildPreview downsamples on the GUI thread. For a 400x400 frame
    // that is fine; if the frame is much larger this becomes the next
    // bottleneck — the downsample could move into the read worker if a profile
    // ever shows it.
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
