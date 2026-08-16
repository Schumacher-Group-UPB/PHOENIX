#ifdef SFML_RENDER

#include "gui/panels/matrix_panel_window.hpp"

#include <algorithm>
#include <string>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/render_window.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.open ) return;

    auto& sys = ctx.solver.system;

    ImGui::SetNextWindowSize( ImVec2( 600, 640 ), ImGuiCond_FirstUseEver );
    if ( p.saved_dock_id != 0 )
        ImGui::SetNextWindowDockID( p.saved_dock_id, ImGuiCond_Appearing );
    ImGui::Begin( p.title.c_str(), &p.open );
    p.saved_dock_id = ImGui::GetWindowDockID();

    // ---- Toolbar Row 1: matrix selector | display mode | view toggle | save ----
    ImGui::SetNextItemWidth( 200.f );
    const char* combo_preview = ctx.matrices.validIndex( p.selected )
        ? ctx.matrices[p.selected].label.c_str()
        : "---";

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

    // Display mode selector (complex matrices only) - Row 1
    if ( ctx.matrices.validIndex( p.selected ) && ctx.matrices[p.selected].isComplex() ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 80.f );
        int mode_int = (int)p.display_mode;
        if ( displayModeCombo( "##dmode", mode_int ) )
            p.display_mode = (DisplayMode)mode_int;
    }

    ImGui::SameLine();
    {
        static const char* view_labels[] = { "Image", "Line cut", "3D" };
        int vm = (int)p.view_mode;
        ImGui::SetNextItemWidth( 90.f );
        if ( ImGui::BeginCombo( "##viewmode", view_labels[vm] ) ) {
            for ( int i = 0; i < 3; i++ ) {
                bool sel = ( vm == i );
                if ( ImGui::Selectable( view_labels[i], sel ) )
                    p.view_mode = (MatrixPanel::ViewMode)i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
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
        // Freeze button (color turns orange when frozen)
        toggleButton( "Freeze##frz", "Unfreeze##frz", p.frozen, ImVec4( 0.75f, 0.45f, 0.10f, 0.9f ) );
        attachTooltip( p.frozen
                       ? "Panel frozen: GPU updates paused. Click to resume."
                       : "Freeze this panel at its current state while others keep updating" );
        ImGui::SameLine();
        // Linked zoom toggle
        toggleButton( "Link view##lnk", nullptr, p.linked_zoom, ImVec4( 0.20f, 0.60f, 0.80f, 0.8f ) );
        attachTooltip( p.linked_zoom
                       ? "Linked: zoom/pan changes propagate to all other linked panels. Click to unlink."
                       : "Link zoom/pan with other panels that also have this enabled" );
    }

    if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
        ImGui::SameLine();
        // A region that spans the whole grid (the default) is not yet a real
        // selection — offer picking one instead of showing/hiding an empty region.
        const bool full = sys.history_matrix_start_x == 0 && sys.history_matrix_start_y == 0 &&
                          sys.history_matrix_end_x == sys.p.N_c && sys.history_matrix_end_y == sys.p.N_r;
        const char* hr_label;
        if ( full )
            hr_label = p.history_region_active ? "Cancel Pick##hr" : "Pick History Region##hr";
        else
            hr_label = p.history_region_active ? "Hide History Region##hr" : "Show History Region##hr";
        if ( ImGui::Button( hr_label ) )
            p.history_region_active = !p.history_region_active;
        attachTooltip( full
                       ? "Draw a rectangle on the image to choose the history-matrix output region"
                       : "Show/hide the history-matrix output region; drag on the image to draw a new one" );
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

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
