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
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.open ) return;

    auto& sys = ctx.system();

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

    // Display mode selector (complex matrices only) - Row 1
    if ( ctx.matrices.validIndex( p.selected ) && ctx.matrices[p.selected].isComplex() ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 80.f );
        int mode_int = static_cast<int>( p.display_mode );
        if ( displayModeCombo( "##dmode", mode_int ) )
            p.display_mode = static_cast<DisplayMode>( mode_int );
    }

    ImGui::SameLine();
    {
        // Line-cut and 3D read the matrix live every frame and keep nothing of
        // their own, so they have no data on a result panel. Only the 2D image
        // survives a stop (the PixelImage is the panel's own copy), so a result
        // panel is pinned to it.
        ImGui::BeginDisabled( p.is_result );
        static const char* view_labels[] = { "Image", "Line cut", "3D" };
        int vm = std::clamp( static_cast<int>( p.view_mode ), 0, (int)std::size( view_labels ) - 1 );
        ImGui::SetNextItemWidth( 90.f );
        if ( ImGui::BeginCombo( "##viewmode", view_labels[vm] ) ) {
            for ( int i = 0; i < (int)std::size( view_labels ); i++ ) {
                bool sel = ( vm == i );
                if ( ImGui::Selectable( view_labels[i], sel ) )
                    p.view_mode = static_cast<MatrixPanel::ViewMode>( i );
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::EndDisabled();
        attachTooltip( "Switch between 2D image, 1D line-cut, and 3D surface views" );
    }

    ImGui::SameLine();
    if ( ImGui::Button( "Save##ss" ) ) {
        std::string fname = "phoenix_" + stripImGuiId( p.title );
        fname += "_t" + std::to_string( (int)sys.p.t );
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
    if ( p.view_mode == MatrixPanel::ViewMode::LineCut
         && ctx.matrices.validIndex( p.selected ) && ctx.matrices[p.selected].isComplex() ) {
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
    ImGui::SliderInt( "DL rate##dl", &p.download_every, 1, 32 );
    p.download_every = std::max( 1, p.download_every );
    attachTooltip( "GPU->CPU refresh rate: update display every N-th simulation frame.\n"
                   "1 = every frame (smoothest), higher = lower bandwidth overhead." );

    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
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

    // ---- Range info (always visible when data is available) ----
    if ( !p.hist_min.empty() )
        ImGui::TextDisabled( "range: %.3e  \xe2\x80\x94  %.3e", p.hist_min.back(), p.hist_max.back() );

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
