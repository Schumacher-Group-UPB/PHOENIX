#ifdef SFML_RENDER

#include "gui/panels/matrix_panel_window.hpp"

#include <algorithm>
#include <string>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/render_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {
// Everything that feeds the transform + colormap pipeline. A result panel
// re-renders from its retained host buffer, which is a full pass over N^2
// values — far too expensive per frame — so it is repeated only when one of
// these actually changed during this frame's toolbar.
struct ColorizeKey {
    int    mode = 0, cmap = 0, stride = 0;
    bool   log = false, manual = false, shift = false;
    double mn = 0.0, mx = 0.0;
    bool operator==( const ColorizeKey& ) const = default;
};

ColorizeKey colorizeKey( const MatrixPanel& p ) {
    return ColorizeKey{ (int)p.display_mode, p.colormap_idx, p.subsample_3d,
                        p.log_scale, p.use_manual_range, p.fft_shift,
                        p.manual_min, p.manual_max };
}
} // namespace

void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.open ) return;

    auto& sys = ctx.system();

    const ColorizeKey key_before = colorizeKey( p );

    // Whether the displayed values are complex. A result panel answers from
    // what it captured, never from the registry: its row is detached and a
    // later run may not even have that matrix.
    const bool src_is_complex =
        p.is_result ? p.result_is_complex
                    : ( ctx.matrices.validIndex( p.selected ) && ctx.matrices[p.selected].isComplex() );
    const bool has_result_data = p.result_N_c > 0 && p.result_N_r > 0;

    ImGui::SetNextWindowSize( ImVec2( 600, 640 ), ImGuiCond_FirstUseEver );
    if ( p.saved_dock_id != 0 )
        ImGui::SetNextWindowDockID( p.saved_dock_id, ImGuiCond_Appearing );
    beginWindow( ctx, p.title.c_str(), &p.open );
    // Keep the last real dock node: a window rendered outside the main
    // dockspace (popped out into its own OS window) reports node 0, which
    // would otherwise erase where it should return to.
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() )
        p.saved_dock_id = dock_id;

    // ---- Toolbar Row 1: matrix selector | display mode | view toggle | save ----
    ImGui::SetNextItemWidth( 200.f );
    const char* combo_preview = ctx.matrices.validIndex( p.selected )
        ? ctx.matrices[p.selected].label.c_str()
        : "---";

    // A result panel is not bound to the registry any more (selected == -1), so
    // the selector is disabled rather than offering to re-bind it to a matrix of
    // some later run — that would silently turn a kept result back into a live
    // view of different data.
    ImGui::BeginDisabled( p.is_result );
    if ( ImGui::BeginCombo( "##matsel", combo_preview ) ) {
        for ( int i = 0; i < ctx.matrices.count(); i++ ) {
            const auto& d = ctx.matrices[i];
            const bool disabled = !d.available;
            if ( disabled ) ImGui::BeginDisabled();
            bool sel = ( p.selected == i );
            if ( ImGui::Selectable( d.label.c_str(), sel ) ) {
                p.selected = i;
                p.title = d.label + "##view_" + std::to_string( p.panel_id );
            }
            if ( disabled ) {
                ImGui::EndDisabled();
                if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                    ImGui::SetTooltip( "Not active in this simulation (enable with matching CLI flag)" );
            }
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    ImGui::EndDisabled();

    // Display mode selector (complex matrices only) - Row 1.
    // Enabled on result panels too: the retained buffer holds the raw complex
    // values, so every mode is still reachable after the run has ended.
    if ( src_is_complex ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 80.f );
        int mode_int = static_cast<int>( p.display_mode );
        if ( displayModeCombo( "##dmode", mode_int ) )
            p.display_mode = static_cast<DisplayMode>( mode_int );
    }

    ImGui::SameLine();
    {
        // The 2D image and the line cut both resample the panel's retained
        // buffer, so both work on a result panel. The 3D surface still walks
        // the registry every frame and keeps nothing of its own, so it stays
        // disabled once the run is gone.
        static const char* view_labels[] = { "Image", "Line cut", "3D" };
        int vm = std::clamp( static_cast<int>( p.view_mode ), 0, (int)std::size( view_labels ) - 1 );
        ImGui::SetNextItemWidth( 90.f );
        if ( ImGui::BeginCombo( "##viewmode", view_labels[vm] ) ) {
            for ( int i = 0; i < (int)std::size( view_labels ); i++ ) {
                const bool item_disabled =
                    p.is_result && ( i == (int)MatrixPanel::ViewMode::Surface3D
                                     || ( i == (int)MatrixPanel::ViewMode::LineCut && !has_result_data ) );
                if ( item_disabled ) ImGui::BeginDisabled();
                bool sel = ( vm == i );
                if ( ImGui::Selectable( view_labels[i], sel ) )
                    p.view_mode = static_cast<MatrixPanel::ViewMode>( i );
                if ( sel ) ImGui::SetItemDefaultFocus();
                if ( item_disabled ) ImGui::EndDisabled();
            }
            ImGui::EndCombo();
        }
        attachTooltip( "Switch between 2D image, 1D line-cut, and 3D surface views" );
    }

    ImGui::SameLine();
    if ( ImGui::Button( "Save##ss" ) ) {
        std::string fname = "phoenix_" + stripImGuiId( p.title );
        // A result panel is stamped with the time of the run it froze, not with
        // the live one — after a relaunch those are different runs.
        const double t_stamp = p.is_result ? p.result_t : (double)sys.p.t;
        fname += "_t" + std::to_string( (int)t_stamp );
        bool ok = false;
        std::string saved_path;
        if ( p.view_mode == MatrixPanel::ViewMode::Image2D && p.image.tex ) {
            saved_path = fname + "_image.png";
            sf::Image img = p.image.tex->getTexture().copyToImage();
            ok = img.saveToFile( saved_path );
        } else {
            // For line-cut and 3D views, capture the full window
            auto winSize = ctx.window.window.getSize();
            sf::Texture capTex;
            (void)capTex.resize( { winSize.x, winSize.y } );
            capTex.update( ctx.window.window );
            sf::Image img = capTex.copyToImage();
            saved_path = fname + ( p.view_mode == MatrixPanel::ViewMode::LineCut ? "_lines.png" : "_volume.png" );
            ok = img.saveToFile( saved_path );
        }
        p.save_status_msg = ok ? ( "Saved: " + saved_path ) : ( "ERROR: could not write " + saved_path );
    }
    if ( ImGui::IsItemHovered() ) {
        if ( p.save_status_msg.empty() )
            ImGui::SetTooltip( "Save current view to PNG (_image / _lines / _volume)" );
        else
            ImGui::SetTooltip( "%s", p.save_status_msg.c_str() );
    }

    // ---- Line-cut component visibility / legend (only in 1D mode, complex matrices) ----
    if ( p.view_mode == MatrixPanel::ViewMode::LineCut && src_is_complex ) {
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 1.f, 1.f, 1.f, 1.f ) );
        ImGui::Checkbox( "abs##slck", &p.show_abs_curve );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 0.3f, 1.f, 0.3f, 1.f ) );
        ImGui::Checkbox( "re##slck", &p.show_re_curve );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 1.f, 0.5f, 0.1f, 1.f ) );
        ImGui::Checkbox( "im##slck", &p.show_im_curve );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 0.4f, 0.8f, 1.f, 1.f ) );
        ImGui::Checkbox( "arg##slck", &p.show_arg_curve );
        ImGui::PopStyleColor();
    }

    // ---- Toolbar Row 2: log scale | fix range | skip | colormap ----
    ImGui::Checkbox( "Log##log", &p.log_scale );
    attachTooltip( "Display values on a log10 scale" );

    ImGui::SameLine();
    ImGui::Checkbox( "Fix range##fr", &p.use_manual_range );
    attachTooltip( "Lock colormap to a fixed min/max instead of auto-scaling" );

    ImGui::SameLine();
    ImGui::SetNextItemWidth( 80.f );
    // Download cadence only means something while a solver is producing frames.
    ImGui::BeginDisabled( p.is_result );
    ImGui::SliderInt( "DL rate##dl", &p.download_every, 1, 32 );
    ImGui::EndDisabled();
    p.download_every = std::max( 1, p.download_every );
    attachTooltip( "GPU->CPU refresh rate: update display every N-th simulation frame.\n"
                   "1 = every frame (smoothest), higher = lower bandwidth overhead." );

    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
    // Colormap stays live on a result panel: recolorizing only needs the
    // retained values.
    ctx.colormaps.combo( "##cmap", p.colormap_idx );

    ImGui::SameLine();
    ImGui::Checkbox( "Square##sq", &p.square_aspect );
    attachTooltip( "Force square pixels (letterbox to N_c:N_r aspect ratio)" );

    ImGui::SameLine();
    ImGui::Checkbox( "FFT shift##fftsh", &p.fft_shift );
    attachTooltip( "Remap indices so DC (k=0) is at the centre instead of the corners" );

    ImGui::SameLine();
    if ( ImGui::SmallButton( "Reset view##rvbtn" ) ) {
        p.zoom_scale = 1.0f;
        p.pan_u = p.pan_v = 0.0f;
    }
    attachTooltip( "Reset zoom and pan to default (double-click image also works)" );

    if ( p.view_mode != MatrixPanel::ViewMode::LineCut ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 80.f );
        ImGui::SliderInt( "Stride##3ds", &p.subsample_3d, 1, 64 );
        attachTooltip( "Subsampling stride - display every N-th pixel (1 = full, higher = faster)" );
    }

    // ---- Row 3: overlay toggles (colorbar | axis ticks | freeze | linked zoom) ----
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
        ImGui::Checkbox( "Colorbar##cb", &p.show_colorbar );
        attachTooltip( "Show a colorbar legend on the right edge of the image" );
        ImGui::SameLine();
        ImGui::Checkbox( "Axes##at", &p.show_axis_ticks );
        attachTooltip( "Overlay physical coordinate tick marks along the image edges" );
        ImGui::SameLine();
    }
    {
        // Freeze button (color turns orange when frozen). A result panel is
        // frozen permanently — there is no run left to resume it against — so
        // the toggle is disabled rather than lying about what unfreezing does.
        ImGui::BeginDisabled( p.is_result );
        toggleButton( "Freeze##frz", "Unfreeze##frz", p.frozen, ImVec4( 0.75f, 0.45f, 0.10f, 0.9f ) );
        ImGui::EndDisabled();
        attachTooltip( p.is_result
                       ? "Result panel: the run that produced it has ended."
                       : p.frozen
                       ? "Panel frozen: GPU updates paused. Click to resume."
                       : "Freeze this panel at its current state while others keep updating" );
        ImGui::SameLine();
        toggleButton( "Link view##lnk", nullptr, p.linked_zoom, ImVec4( 0.20f, 0.60f, 0.80f, 0.8f ) );
        attachTooltip( p.linked_zoom
                       ? "Linked: zoom/pan changes propagate to all other linked panels. Click to unlink."
                       : "Link zoom/pan with other panels that also have this enabled" );
    }

    if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
        ImGui::SameLine();
        // Two independent controls: pick a region by drawing a rectangle, and
        // show/hide the current region overlay. Both act on the LIVE system's
        // history-matrix region, which a result panel's grid no longer matches —
        // so they are disabled there.
        ImGui::BeginDisabled( p.is_result );
        if ( ImGui::Button( p.history_region_pick ? "Cancel Pick##hr" : "Pick Region##hr" ) )
            p.history_region_pick = !p.history_region_pick;
        attachTooltip( "Drag a rectangle on the image to choose the history-matrix output region" );
        ImGui::SameLine();
        if ( ImGui::Button( p.show_history_region ? "Hide Region##hr" : "Show Region##hr" ) )
            p.show_history_region = !p.show_history_region;
        attachTooltip( "Show/hide the history-matrix output region overlay" );
        ImGui::EndDisabled();
    }

    // ---- Manual range inputs (Row 4, only when Fix range is active) ----
    if ( p.use_manual_range ) {
        ImGui::SetNextItemWidth( 130.f );
        ImGui::InputDouble( "Min##mn", &p.manual_min, 0, 0, "%.4e" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 130.f );
        ImGui::InputDouble( "Max##mx", &p.manual_max, 0, 0, "%.4e" );
    }

    // ---- Re-render a result panel when a colorize control changed ----
    // Done here rather than in PanelManager::updateAll(): once the run is
    // stopped the frame loop skips updateAll() entirely (no solver, no new
    // data), so the panel itself has to drive its own re-transform.
    if ( p.is_result ) {
        if ( !( colorizeKey( p ) == key_before ) ) p.result_dirty = true;
        ctx.panels.refreshResultIfDirty( ctx, p );
    }

    // ---- Range info (always visible when data is available) ----
    // A result panel that re-rendered reports the range of the mode it is
    // showing NOW; hist_min/hist_max are the run's time series and still hold
    // the mode it was stopped in.
    if ( p.is_result && p.result_range_valid )
        ImGui::TextDisabled( "range: %.3e  \xe2\x80\x94  %.3e", p.result_vmin, p.result_vmax );
    else if ( !p.hist_min.empty() )
        ImGui::TextDisabled( "range: %.3e  \xe2\x80\x94  %.3e", p.hist_min.back(), p.hist_max.back() );
    else if ( p.is_result )
        ImGui::TextDisabled( "range: n/a" ); // keeps the SameLine() below anchored

    // ---- Retained-memory readout (result panels only) ----
    // Result panels hold a full host copy of the run's matrix (~16 MB at
    // 1024^2 complex). Make that visible, and say how to get it back.
    if ( p.is_result && p.retainedBytes() > 0 ) {
        ImGui::SameLine();
        const double mb_self  = (double)p.retainedBytes() / ( 1024.0 * 1024.0 );
        const double mb_total = (double)ctx.panels.retainedResultBytes() / ( 1024.0 * 1024.0 );
        ImGui::TextDisabled( "| retained: %.1f MB", mb_self );
        attachTooltip( "Result data kept in host memory: %d\xc3\x97%d %s\n"
                       "This panel: %.1f MB   All result panels: %.1f MB\n"
                       "Close this panel to release it.",
                       p.result_N_c, p.result_N_r,
                       p.result_is_complex ? "complex" : "real",
                       mb_self, mb_total );
    }

    // ---- View mode dispatch ----
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D )
        renderMatrixPanelImage2D( ctx, p, avail );
    else if ( p.view_mode == MatrixPanel::ViewMode::LineCut )
        renderMatrixPanelLineCut( ctx, p, avail );
    else
        renderMatrixPanelSurface3D( ctx, p );

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
