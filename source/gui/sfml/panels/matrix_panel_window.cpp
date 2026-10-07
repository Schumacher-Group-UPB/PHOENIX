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
#include "gui/render/panel_export.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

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

// The line-cut component toggles are stored as individual bools
// (show_abs_curve & co — layout persistence serialises those), while
// componentToggleRow operates on a bitmask. These two convert between the
// views; linecut_comp_mask on MatrixPanel is rebuilt from the bools each frame.
unsigned linecutMaskFromBools( const MatrixPanel& p ) {
    unsigned mask = 0;
    if ( p.show_abs_curve ) mask |= CompAbs;
    if ( p.show_re_curve  ) mask |= CompRe;
    if ( p.show_im_curve  ) mask |= CompIm;
    if ( p.show_arg_curve ) mask |= CompArg;
    return mask;
}

void applyMaskToBools( MatrixPanel& p, unsigned mask ) {
    p.show_abs_curve = ( mask & CompAbs ) != 0;
    p.show_re_curve  = ( mask & CompRe  ) != 0;
    p.show_im_curve  = ( mask & CompIm  ) != 0;
    p.show_arg_curve = ( mask & CompArg ) != 0;
}
} // namespace

void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.open ) return;

    ImGui::SetNextWindowSize( ImVec2( 600, 640 ), ImGuiCond_FirstUseEver );
    if ( p.saved_dock_id != 0 )
        ImGui::SetNextWindowDockID( p.saved_dock_id, ImGuiCond_Appearing );
    beginWindow( ctx, p.title.c_str(), &p.open );
    // Keep the last real dock node: a window rendered outside the main
    // dockspace (popped out into its own OS window) reports node 0, which
    // would otherwise erase where it should return to.
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() )
        p.saved_dock_id = dock_id;

    // The shared toolbar + view body, factored out so the history viewer can
    // embed the same full matrix plot inside a tab without opening a window of
    // its own.
    renderMatrixPanelBody( ctx, p );

    endWindow();
}

void renderMatrixPanelBody( GuiContext& ctx, MatrixPanel& p ) {
    auto& sys = ctx.system();

    const ColorizeKey key_before = colorizeKey( p );

    // Whether the displayed values are complex. A result panel answers from
    // what it captured, never from the registry: its row is detached and a
    // later run may not even have that matrix.
    const bool src_is_complex =
        p.is_result ? p.result_is_complex
                    : ( ctx.matrices.validIndex( p.selected ) && ctx.matrices[p.selected].isComplex() );
    const bool has_result_data = p.result_N_c > 0 && p.result_N_r > 0;

    // Groups wrap onto a new row via beginToolbarGroup when they do not fit;
    // per-view-mode controls are hidden (not disabled) — except result-panel
    // state restrictions, which stay BeginDisabled.
    //
    // Tighter vertical spacing for the toolbar only: the groups are two rows
    // (caption + controls) each, so the default ItemSpacing.y makes the wrapped
    // rows look far apart. The horizontal spacing is left alone.
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing,
                         ImVec2( ImGui::GetStyle().ItemSpacing.x, 3.f ) );

    beginToolbarGroup( "Source" );
    {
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
                    p.selected     = i;
                    p.needs_redraw = true; // redraw once even while paused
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

        // Display mode selector (complex matrices only).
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
            // buffer, so both work on a result panel. The 3D surface reads the
            // same retained buffer too (renderMatrixPanelBody / the surface3d
            // result branch), so all three are reachable on a result panel — as
            // long as there IS retained data. A result panel with no data yet
            // (result_N == 0) can only offer the 2D view.
            static const char* view_labels[] = { "Image", "Line cut", "3D" };
            int vm = std::clamp( static_cast<int>( p.view_mode ), 0, (int)std::size( view_labels ) - 1 );
            ImGui::SetNextItemWidth( 90.f );
            if ( ImGui::BeginCombo( "##viewmode", view_labels[vm] ) ) {
                for ( int i = 0; i < (int)std::size( view_labels ); i++ ) {
                    const bool item_disabled =
                        p.is_result && !has_result_data &&
                        ( i != (int)MatrixPanel::ViewMode::Image2D );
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
    }
    endToolbarGroup();
    toolbarSeparator( "Scale" );

    beginToolbarGroup( "Scale" );
    {
        // Shared row: the panel keeps its own serialized fields, the widget is
        // a local ScaleControls view over them.
        ScaleControls sc;
        sc.log       = p.log_scale;
        sc.fix_range = p.use_manual_range;
        sc.vmin      = (float)p.manual_min;
        sc.vmax      = (float)p.manual_max;
        sc.colormap  = p.colormap_idx;
        if ( scaleControlsRow( "##mp_scale", ctx.colormaps, sc,
                               ScaleShowLog | ScaleShowFixRange | ScaleShowColormap ) ) {
            p.log_scale        = sc.log;
            p.use_manual_range = sc.fix_range;
            p.manual_min       = (double)sc.vmin;
            p.manual_max       = (double)sc.vmax;
            p.colormap_idx     = sc.colormap;
        }

        if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
            ImGui::SameLine();
            ImGui::Checkbox( "Colorbar##cb", &p.show_colorbar );
            attachTooltip( "Show a colorbar legend on the right edge of the image" );
            ImGui::SameLine();
            ImGui::Checkbox( "Axes##at", &p.show_axis_ticks );
            attachTooltip( "Draw physical coordinate tick marks outside the image edges" );
        }
    }
    endToolbarGroup();
    toolbarSeparator( "View" );

    beginToolbarGroup( "View" );
    {
        ImGui::Checkbox( "Square##sq", &p.square_aspect );
        attachTooltip( "Force square pixels (letterbox to N_c:N_r aspect ratio)" );
        ImGui::SameLine();
        ImGui::Checkbox( "FFT shift##fftsh", &p.fft_shift );
        attachTooltip( "Remap indices so DC (k=0) is at the centre instead of the corners" );
        ImGui::SameLine();
        if ( ImGui::Button( "Reset view##rvbtn" ) ) {
            p.zoom_scale = 1.0f;
            p.pan_u = p.pan_v = 0.0f;
            p.request_3d_reset = true; // consumed by the Surface3D render
        }
        attachTooltip( "Reset zoom, pan and (in 3D) the camera. Double-clicking the plot does the same." );
        ImGui::SameLine();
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
        }
        ImGui::SameLine();
        toggleButton( "Link view##lnk", nullptr, p.linked_zoom, ImVec4( 0.20f, 0.60f, 0.80f, 0.8f ) );
        attachTooltip( p.linked_zoom
                       ? "Linked: zoom/pan changes propagate to all other linked panels. Click to unlink."
                       : "Link zoom/pan with other panels that also have this enabled" );
        ImGui::SameLine();
        // Download cadence only means something while a solver is producing frames.
        ImGui::BeginDisabled( p.is_result );
        ImGui::SetNextItemWidth( 80.f );
        ImGui::SliderInt( "DL rate##dl", &p.download_every, 1, 32 );
        ImGui::EndDisabled();
        p.download_every = std::max( 1, p.download_every );
        attachTooltip( "How often the device buffer is downloaded to the host for display \xe2\x80\x94 1 = every frame" );
        if ( p.view_mode != MatrixPanel::ViewMode::LineCut ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 80.f );
            ImGui::SliderInt( "Stride##3ds", &p.subsample_3d, 1, 64 );
            attachTooltip( "Subsampling stride - display every N-th pixel (1 = full, higher = faster)" );
        }
        if ( p.view_mode == MatrixPanel::ViewMode::LineCut ) {
            ImGui::SameLine();
            ImGui::Checkbox( "Mini##lcmini", &p.linecut_minimap );
            attachTooltip( "Corner minimap on the line cut showing the picked cut" );
            ImGui::SameLine();
            autoscaleButtons( "##lc_auto", p.linecut_follow );
        }
    }
    endToolbarGroup();

    if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
        toolbarSeparator( "History region" );
        beginToolbarGroup( "History region" );
        {
            // Both act on the LIVE system's history-matrix region, which a result
            // panel's grid no longer matches — so they are disabled there.
            ImGui::BeginDisabled( p.is_result );
            if ( ImGui::Button( p.history_region_pick ? "Cancel Pick##hr" : "Pick Region##hr" ) )
                p.history_region_pick = !p.history_region_pick;
            attachTooltip( "Drag on the image to select the sub-rectangle that --historyMatrix records.\n"
                           "The selection is used for history output and the History panel." );
            ImGui::SameLine();
            if ( ImGui::Button( p.show_history_region ? "Hide Region##hr" : "Show Region##hr" ) )
                p.show_history_region = !p.show_history_region;
            attachTooltip( "Stop drawing the selection overlay. The region itself is kept." );
            ImGui::EndDisabled();
        }
        endToolbarGroup();

        toolbarSeparator( "Track" );
        beginToolbarGroup( "Track" );
        {
            const bool valid_mat   = ctx.matrices.validIndex( p.selected );
            const bool complex_mat = valid_mat && ctx.matrices[p.selected].isComplex();
            const bool live        = !p.is_result && valid_mat;

            // Arm exactly one tracking tool (and never the history-region picker):
            // the hover previews/commits in the 2D view assume a single active tool.
            const auto armOnly = [&]( bool& tool, bool on ) {
                p.topology_tool = p.line_tool = p.point_tool = false;
                p.history_region_pick  = false;
                p.topology_dragging    = false;
                p.region_dragging      = false;
                tool = on;
            };
            const ImVec4 accent( 0.20f, 0.62f, 0.42f, 0.9f );

            ImGui::BeginDisabled( !live || !complex_mat || p.fft_shift );
            if ( toggleButton( "Topology##trk", nullptr, p.topology_tool, accent ) )
                armOnly( p.topology_tool, p.topology_tool );
            ImGui::EndDisabled();
            attachTooltip( "Drag on the image: press at the centre, drag out to the radius.\n"
                           "A click without dragging tracks the whole matrix.\n"
                           "(Needs a complex matrix, no FFT-shift.)" );

            ImGui::SameLine();
            ImGui::BeginDisabled( !live );
            if ( toggleButton( "Line##trk", nullptr, p.line_tool, accent ) )
                armOnly( p.line_tool, p.line_tool );
            ImGui::EndDisabled();
            attachTooltip( "Hover the image to preview a cut (line + data inset);\n"
                           "click to start tracking it. Pick the direction with X / Y." );
            if ( p.line_tool ) {
                ImGui::SameLine();
                ImGui::RadioButton( "X##trkaxis", &p.line_axis, 0 );
                ImGui::SameLine();
                ImGui::RadioButton( "Y##trkaxis", &p.line_axis, 1 );
                attachTooltip( "Line-cut direction: X cuts a column (plot along y),\n"
                               "Y cuts a row (plot along x)." );
            }

            ImGui::SameLine();
            ImGui::BeginDisabled( !live );
            if ( toggleButton( "Point##trk", nullptr, p.point_tool, accent ) )
                armOnly( p.point_tool, p.point_tool );
            ImGui::EndDisabled();
            attachTooltip( "Hover the image to preview the tracked value at the pixel;\n"
                           "click to start tracking it (same as right-click on the image)." );
        }
        endToolbarGroup();
    }

    toolbarSeparator( "Export" );
    beginToolbarGroup( "Export" );
    {
        if ( ImGui::Button( "Save##ss" ) ) {
            // Matrix label for the filename: from the registry for live panels,
            // from the retained result metadata for frozen ones.
            std::string matrix_label;
            if ( p.is_result )
                matrix_label = p.result_label;
            else if ( ctx.matrices.validIndex( p.selected ) )
                matrix_label = ctx.matrices[p.selected].label;
            // A result panel is stamped with the time of the run it froze, not with
            // the live one — after a relaunch those are different runs.
            const double t_stamp = p.is_result ? p.result_t : (double)sys.p.t;
            // All three views land in <outputPath>/screenshots/ with a
            // collision-resistant name.
            bool        ok = false;
            std::string path;
            if ( p.view_mode == MatrixPanel::ViewMode::Image2D && p.image.tex ) {
                // The 2D image is its own RenderTexture, so it can be copied
                // texture-for-texture (true WYSIWYG of the raster).
                path = uniqueExportPath(
                    exportDir( sys, ExportKind::Screenshot ),
                    exportFileName( "matrix", matrix_label, t_stamp, "image", "png" ) );
                ok = p.image.tex->getTexture().copyToImage().saveToFile( path );
            } else {
                // Line-cut and 3D have no RenderTexture, so the whole window is
                // captured instead — the shared plot-panel fallback.
                const char* kind = ( p.view_mode == MatrixPanel::ViewMode::LineCut ) ? "lines" : "volume";
                path               = saveWindowPng( ctx, "matrix", matrix_label, kind, t_stamp );
                ok                 = !path.empty();
            }
            p.save_status_msg = ok ? ( "Saved: " + path ) : ( "ERROR: could not write " + path );
        }
        if ( ImGui::IsItemHovered() ) {
            if ( p.save_status_msg.empty() )
                ImGui::SetTooltip( "Save current view to PNG (_image / _lines / _volume)" );
            else
                ImGui::SetTooltip( "%s", p.save_status_msg.c_str() );
        }
    }
    endToolbarGroup();
    // endToolbarGroup() already left the cursor on a fresh row below the groups
    // (no SameLine flow to escape), so anything below flows normally.
    ImGui::PopStyleVar();

    // Line-cut component visibility / legend (only in 1D mode, complex matrices):
    // rendered through the shared colour-coded row; the mask is a view over the
    // panel's show_*_curve bools (kept for layout persistence).
    if ( p.view_mode == MatrixPanel::ViewMode::LineCut && src_is_complex ) {
        p.linecut_comp_mask = linecutMaskFromBools( p );
        if ( componentToggleRow( "##lc_comp", p.linecut_comp_mask,
                                 CompAbs | CompRe | CompIm | CompArg, nullptr ) )
            applyMaskToBools( p, p.linecut_comp_mask );
    }

    // Re-render when a colorize control changed. A result panel re-transforms
    // here directly (once stopped there is no solver, so updateAll() is not
    // called); a live panel flags a one-shot redraw that the frame loop consumes
    // even while paused, so toolbar edits reflect without waiting for the run.
    if ( p.is_result ) {
        if ( !( colorizeKey( p ) == key_before ) ) p.result_dirty = true;
        ctx.panels.refreshResultIfDirty( ctx, p );
    } else if ( !( colorizeKey( p ) == key_before ) ) {
        p.needs_redraw = true;
    }

    // Range info (always visible when data is available). A result panel that
    // re-rendered reports the range of the mode it is showing NOW;
    // hist_min/hist_max are the run's time series and still hold the mode it
    // was stopped in.
    if ( p.is_result && p.result_range_valid )
        ImGui::TextDisabled( "range: %.3e  \xe2\x80\x94  %.3e", p.result_vmin, p.result_vmax );
    else if ( !p.hist_min.empty() )
        ImGui::TextDisabled( "range: %.3e  \xe2\x80\x94  %.3e", p.hist_min.back(), p.hist_max.back() );
    else if ( p.is_result )
        ImGui::TextDisabled( "range: n/a" ); // keeps the SameLine() below anchored

    // Retained-memory readout (result panels only). Result panels hold a full
    // host copy of the run's matrix (~16 MB at 1024^2 complex). Make that
    // visible, and say how to get it back.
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

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D )
        renderMatrixPanelImage2D( ctx, p, avail );
    else if ( p.view_mode == MatrixPanel::ViewMode::LineCut )
        renderMatrixPanelLineCut( ctx, p, avail );
    else
        renderMatrixPanelSurface3D( ctx, p );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
