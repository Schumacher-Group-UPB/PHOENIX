#ifdef SFML_RENDER

#include "gui/windows/history_viewer_window.hpp"

#include <algorithm>
#include <cstdio>
#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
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
    auto& sys = ctx.solver.system;
    char fname[256];
    std::snprintf( fname, sizeof( fname ), "history_%s_%.4f.png", loaded_.key.c_str(), (double)loaded_.t );
    const std::string path = sys.filehandler.outputPath + fname;
    status_ = image_.tex->getTexture().copyToImage().saveToFile( path )
        ? ( "Saved: " + path )
        : ( "ERROR: could not write " + path );
}

void HistoryViewerWindow::render( GuiContext& ctx ) {
    if ( !open ) return;
    auto& sys = ctx.solver.system;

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
    }

    ImGui::SetNextWindowSize( ImVec2( 660, 700 ), ImGuiCond_FirstUseEver );
    ImGui::Begin( "History Viewer", &open );

    const auto keys = index_.keys();
    if ( keys.empty() ) {
        ImGui::TextWrapped( "No history matrices found in '%s'.\n\n"
                            "Enable \"Output History Matrix\" (Parameters -> Output) and run the "
                            "simulation; files appear in the timeoutput subfolder.", dir.c_str() );
        ImGui::End();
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
        }
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Rescan##hview" ) ) dirty_ = true;
        attachTooltip( "Re-scan the output directory for new history files" );

        ImGui::SameLine();
        int dm = (int)display_mode_;
        if ( displayModeCombo( "##hview_dmode", dm ) ) {
            display_mode_ = (DisplayMode)dm;
            loaded_ = {}; // range/colors changed — rebuild
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 90.f );
        if ( ctx.colormaps.combo( "##hview_cmap", colormap_idx_ ) ) loaded_ = {};
        ImGui::SameLine();
        if ( ImGui::Checkbox( "Log##hview_log", &log_scale_ ) ) loaded_ = {};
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
        if ( ImGui::SliderInt( "##hview_t", &frame_idx_, 0, n - 1, tlabel ) )
            loaded_ = {};
        ImGui::SameLine();
        if ( ImGui::SmallButton( playing_ ? "Stop##hplay" : "Play##hplay" ) )
            playing_ = !playing_;
        ImGui::SameLine();
        if ( ImGui::SmallButton( "Export PNG##hview" ) ) exportPng( ctx );
    }

    // ---- Playback advance ----
    if ( playing_ && n > 1 ) {
        play_timer_ += ImGui::GetIO().DeltaTime;
        if ( play_timer_ > 0.25 ) {
            play_timer_ = 0.0;
            frame_idx_ = ( frame_idx_ + 1 ) % n;
            loaded_ = {};
        }
    }

    // ---- Lazy load the selected frame ----
    const HistoryFrame* f = n > 0 ? index_.frameAt( key_, frame_idx_ ) : nullptr;
    if ( f && loaded_.path != f->path ) {
        data_.clear();
        if ( index_.loadFrame( sys.filehandler, *f, data_ ) ) {
            loaded_ = *f;
            rebuildPreview( ctx );
        } else {
            loaded_ = {};
            status_ = "ERROR: could not load " + f->path;
        }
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

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
