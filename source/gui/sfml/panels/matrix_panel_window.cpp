#ifdef SFML_RENDER

#include "gui/panels/matrix_panel_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/render_window.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/widgets/controls.hpp"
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
// (show_abs_curve & co — layout persistence serialises those), while the
// segmented component bar operates on a small bitmask. This converts the bools
// into the segment-mask order (Abs, Re, Im, Arg).
unsigned linecutSegMaskFromBools( const MatrixPanel& p ) {
    unsigned mask = 0;
    if ( p.show_abs_curve ) mask |= 1u << 0;
    if ( p.show_re_curve  ) mask |= 1u << 1;
    if ( p.show_im_curve  ) mask |= 1u << 2;
    if ( p.show_arg_curve ) mask |= 1u << 3;
    return mask;
}

void applyLinecutSegMask( MatrixPanel& p, unsigned mask ) {
    p.show_abs_curve = ( mask & ( 1u << 0 ) ) != 0;
    p.show_re_curve  = ( mask & ( 1u << 1 ) ) != 0;
    p.show_im_curve  = ( mask & ( 1u << 2 ) ) != 0;
    p.show_arg_curve = ( mask & ( 1u << 3 ) ) != 0;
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

    // Is the selected matrix an envelope slot computed INSIDE the physics kernel
    // (any component device-computed)? Then the matrix is not maintained by the
    // solver and the Envelope card offers an opt-in recompute for display.
    bool is_device_envelope = false;
    if ( !p.is_result && ctx.matrices.validIndex( p.selected ) ) {
        const std::string& nm = ctx.matrices[p.selected].name;
        for ( int i = 0; i < ctx.envelopes.count(); i++ ) {
            const auto& d = ctx.envelopes[i];
            if ( d.label == nm && d.source_env
                 && d.source_env->resolvedComputeMode() == Envelope::ComputeMode::Device ) {
                is_device_envelope = true;
                break;
            }
        }
    }

    const ImVec4 accent = Theme::accent();

    // Toolbars use the original-card inline mode: a clicked bubble expands into
    // its own slot in the flow and pushes the following items to the right / onto
    // the next row. The stacked and floating-panel modes remain available.
    const ToolbarExpandMode expand_mode   = ToolbarExpandMode::InlineOriginal;
    const bool              inline_mode   = ( expand_mode != ToolbarExpandMode::FloatingPanel );
    const bool              stacked_bodies = ( expand_mode == ToolbarExpandMode::Inline );

    // A bubble is tinted when its settings differ from the defaults, so the
    // collapsed bar still communicates panel state. Stride is deliberately not
    // part of this: it is auto-initialised per grid (PanelManager) to a value
    // that is rarely 4, and it is a performance knob rather than a setting the
    // user is likely to have "changed".
    const bool scale_active = p.log_scale || p.use_manual_range || p.colormap_idx != -1;
    const bool view_active  = !p.square_aspect || p.fft_shift || !p.show_colorbar || p.show_axis_ticks;
    const bool inter_active = p.linked_zoom || p.frozen || p.download_every > 1;
    const bool hist_active  = !p.show_history_region;
    const bool track_active = p.topology_tool || p.line_tool || p.point_tool;

    ImVec2 pos_src( 0, 0 ), pos_scale( 0, 0 ), pos_view( 0, 0 ), pos_inter( 0, 0 ),
           pos_hist( 0, 0 ), pos_track( 0, 0 ), pos_export( 0, 0 ), pos_env( 0, 0 );
    bool just_src = false, just_scale = false, just_view = false, just_inter = false,
         just_hist = false, just_track = false, just_export = false, just_env = false;

    // Opens one group's detached panel (floating-panel mode).
    auto panel_open = [&]( const char* name, bool* open, bool just, const ImVec2& pos ) -> bool {
        if ( just ) ImGui::SetNextWindowPos( ImVec2( pos.x, pos.y + 4.f ), ImGuiCond_Always );
        const std::string id = std::string( name ) + "###mpcard" + std::to_string( p.panel_id ) + name;
        return beginToolbarPanel( id.c_str(), open );
    };

    // --- group bodies (shared by every expansion mode) ----------------------
    auto body_source = [&]() {
        ImGui::SetNextItemWidth( stacked_bodies ? 240.f : 200.f );
        const char* combo_preview = ctx.matrices.validIndex( p.selected )
            ? ctx.matrices[p.selected].label.c_str()
            : "---";

        // A result panel is not bound to the registry any more (selected == -1), so
        // the selector is disabled rather than offering to re-bind it to a matrix of
        // some later run — that would silently turn a kept result back into a live
        // view of different data.
        { ScopedDisabled lock( p.is_result );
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
          } }

        // Display mode selector (complex matrices only). Enabled on result panels too:
        // the retained buffer holds the raw complex values, so every mode is still
        // reachable after the run has ended.
        if ( src_is_complex ) {
            if ( !stacked_bodies ) ImGui::SameLine();
            ImGui::SetNextItemWidth( stacked_bodies ? 240.f : 80.f );
            int mode_int = static_cast<int>( p.display_mode );
            if ( displayModeCombo( "##dmode", mode_int ) )
                p.display_mode = static_cast<DisplayMode>( mode_int );
        }

        // View mode. The 2D image / line cut / 3D surface all resample the panel's
        // retained buffer, so all three are reachable on a result panel — as long as
        // there IS retained data.
        if ( !stacked_bodies ) ImGui::SameLine();
        static const char* view_labels[] = { "Image", "Line cut", "3D" };
        int vm = std::clamp( static_cast<int>( p.view_mode ), 0, (int)std::size( view_labels ) - 1 );
        ImGui::SetNextItemWidth( stacked_bodies ? 240.f : 100.f );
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
    };

    auto body_scale = [&]() {
        (void)toggleChip( "Log##log", p.log_scale, accent );
        attachTooltip( "Display values on a log10 scale" );

        ImGui::SameLine();
        static const char* k_range_modes[] = { "Auto", "Fixed" };
        int range_mode = p.use_manual_range ? 1 : 0;
        ImGui::SetNextItemWidth( 100.f );
        if ( ImGui::Combo( "##scale_mode", &range_mode, k_range_modes, 2 ) )
            p.use_manual_range = ( range_mode == 1 );
        attachTooltip( "Auto fits the colormap to the data; Fixed locks it to the range here" );

        if ( p.use_manual_range ) {
            ImGui::SameLine();
            float vmin = (float)p.manual_min;
            float vmax = (float)p.manual_max;
            bool  range_changed = false;
            range_changed |= inlineFloat( "min", "##mp_vmin", &vmin, 110.f, "%.3e" );
            ImGui::SameLine();
            range_changed |= inlineFloat( "max", "##mp_vmax", &vmax, 110.f, "%.3e" );
            if ( range_changed ) {
                p.manual_min = (double)vmin;
                p.manual_max = (double)vmax;
            }
        }

        ImGui::SameLine();
        ImGui::SetNextItemWidth( 160.f );
        ctx.colormaps.combo( "##cmap", p.colormap_idx );
        attachTooltip( "Colormap used to colour the values" );
    };

    auto body_view = [&]() {
        (void)toggleChip( "Square##sq", p.square_aspect, accent );
        attachTooltip( "Force square pixels (letterbox to N_c:N_r aspect ratio)" );

        ImGui::SameLine();
        (void)toggleChip( "FFT shift##fftsh", p.fft_shift, accent );
        attachTooltip( "Remap indices so DC (k=0) is at the centre instead of the corners" );

        if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
            ImGui::SameLine();
            (void)toggleChip( "Colorbar##cb", p.show_colorbar, accent );
            attachTooltip( "Show a colorbar legend on the right edge of the image" );

            ImGui::SameLine();
            (void)toggleChip( "Axes##at", p.show_axis_ticks, accent );
            attachTooltip( "Draw physical coordinate tick marks outside the image edges" );
        }

        ImGui::SameLine();
        if ( ghostButton( ICON_ROTATE_LEFT "  Reset view##rvbtn" ) ) {
            p.zoom_scale = 1.0f;
            p.pan_u = p.pan_v = 0.0f;
            p.request_3d_reset = true; // consumed by the Surface3D render
        }
        attachTooltip( "Reset zoom, pan and (in 3D) the camera. Double-clicking the plot does the same." );
    };

    auto body_interaction = [&]() {
        (void)toggleChip( "Link view##lnk", p.linked_zoom, accent );
        attachTooltip( p.linked_zoom
                       ? "Linked: zoom/pan changes propagate to all other linked panels. Click to unlink."
                       : "Link zoom/pan with other panels that also have this enabled" );

        // Freeze: a result panel is frozen permanently — there is no run left to
        // resume it against — so the toggle is disabled rather than lying about
        // what unfreezing does.
        ImGui::SameLine();
        { ScopedDisabled lock( p.is_result );
          (void)toggleChip( p.frozen ? "Unfreeze##frz" : "Freeze##frz", p.frozen, accent ); }
        attachTooltip( p.is_result
                       ? "Result panel: the run that produced it has ended."
                       : p.frozen
                       ? "Panel frozen: GPU updates paused. Click to resume."
                       : "Freeze this panel at its current state while others keep updating" );

        // Download cadence only means something while a solver is producing frames.
        ImGui::SameLine();
        { ScopedDisabled lock( p.is_result );
          (void)inlineInt( "DL rate", "##dl", &p.download_every, 1, 32, 75.f ); }
        p.download_every = std::max( 1, p.download_every );
        attachTooltip( "Redraw this panel every Nth published frame \xe2\x80\x94 1 = every solver output tick" );

        if ( p.view_mode != MatrixPanel::ViewMode::LineCut ) {
            ImGui::SameLine();
            (void)inlineInt( "Stride", "##3ds", &p.subsample_3d, 1, 64, 75.f );
            attachTooltip( "Display every N-th row/column: the panel texture is built at 1/N resolution\n"
                           "(1 = full detail, higher = smaller texture and faster redraw)" );
        }
        if ( p.view_mode == MatrixPanel::ViewMode::LineCut ) {
            ImGui::SameLine();
            (void)toggleChip( "Mini##lcmini", p.linecut_minimap, accent );
            attachTooltip( "Corner minimap on the line cut showing the picked cut" );

            ImGui::SameLine();
            const SegmentItem auto_items[] = { { "Auto X", accent }, { "Auto Y", accent } };
            unsigned           follow      = ( p.linecut_follow.x ? 1u : 0u ) | ( p.linecut_follow.y ? 2u : 0u );
            if ( segmentedMulti( "##lc_auto", auto_items, 2, follow ) ) {
                p.linecut_follow.x = ( follow & 1u ) != 0;
                p.linecut_follow.y = ( follow & 2u ) != 0;
            }
            attachTooltip( "Auto-fit each line-cut axis to the newest data" );
        }
    };

    auto body_history = [&]() {
        // Both act on the LIVE system's history-matrix region, which a result
        // panel's grid no longer matches — so they are disabled there.
        { ScopedDisabled lock( p.is_result );
          (void)toggleChip( p.history_region_pick ? "Cancel Pick##hr_pick" : "Pick Region##hr_pick",
                            p.history_region_pick, accent ); }
        attachTooltip( "Drag on the image to select the sub-rectangle that --output matrices records.\n"
                       "The selection is used for history output and the History panel." );

        ImGui::SameLine();
        (void)toggleChip( "Show Region##hr_show", p.show_history_region, accent );
        attachTooltip( "Stop drawing the selection overlay. The region itself is kept." );
    };

    auto body_track = [&]() {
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

        { ScopedDisabled lock( !live || !complex_mat || p.fft_shift );
          if ( toggleChip( ICON_PROJECT "  Topology##trk_topo", p.topology_tool, accent ) )
              armOnly( p.topology_tool, p.topology_tool ); }
        attachTooltip( "Drag on the image: press at the centre, drag out to the radius.\n"
                       "A click without dragging tracks the whole matrix.\n"
                       "(Needs a complex matrix, no FFT-shift.)" );

        ImGui::SameLine();
        { ScopedDisabled lock( !live );
          if ( toggleChip( ICON_CHART_LINE "  Line##trk_line", p.line_tool, accent ) )
              armOnly( p.line_tool, p.line_tool ); }
        attachTooltip( "Hover the image to preview a cut (line + data inset);\n"
                       "click to start tracking it. Pick the direction with X / Y." );

        if ( p.line_tool ) {
            ImGui::SameLine();
            const SegmentItem axis_items[] = { { "X", accent }, { "Y", accent } };
            (void)segmentedSingle( "##trkaxis", axis_items, 2, p.line_axis );
            attachTooltip( "Line-cut direction: X cuts a column (plot along y),\n"
                           "Y cuts a row (plot along x)." );
        }

        ImGui::SameLine();
        { ScopedDisabled lock( !live );
          if ( toggleChip( ICON_CROSSHAIRS "  Point##trk_point", p.point_tool, accent ) )
              armOnly( p.point_tool, p.point_tool ); }
        attachTooltip( "Hover the image to preview the tracked value at the pixel;\n"
                       "click to start tracking it (same as right-click on the image)." );
    };

    auto body_envelope = [&]() {
        const float tmax = ( sys.t_max > 0.0 ) ? (float)sys.t_max : 1.f;
        (void)toggleChip( "Enable##envrec_en", p.env_enabled, accent );
        attachTooltip( "Evaluate this device-computed envelope on the host and upload it\n"
                       "so the panel can show it. Off by default: the solver computes the\n"
                       "envelope inside its kernel and never reads this matrix, so maintaining\n"
                       "it would be a redundant second evaluation." );

        // One row, like every other card body, so expanding the group does not
        // change the toolbar height.
        if ( !p.env_enabled ) {
            ImGui::SameLine();
            ImGui::TextDisabled( "device-computed" );
            attachTooltip( "Enable to compute this envelope here for visualization." );
            return;
        }

        ImGui::SameLine();
        (void)toggleChip( "Follow sim t##envrec_follow", p.env_follow_sim, accent );
        attachTooltip( "Re-evaluate at the live simulation time as the run advances." );

        ImGui::SameLine();
        ImGui::SetNextItemWidth( 130.f );
        float t = p.env_follow_sim ? (float)sys.p.t : p.env_time;
        if ( ImGui::SliderFloat( "##envrec_t", &t, 0.f, tmax, "%.4g" ) ) {
            p.env_time       = t;
            p.env_follow_sim = false;
            p.env_dirty      = true;
        }
        attachTooltip( "Evaluation time (0 .. t_max). Drag to scrub the moving envelope." );

        ImGui::SameLine();
        if ( accentButton( "Recompute##envrec_go" ) ) p.env_dirty = true;
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "%s", p.env_status.empty()
                                        ? "Host-evaluate the envelope at the chosen time and upload it."
                                        : p.env_status.c_str() );
    };

    auto body_export = [&]() {        if ( accentButton( ICON_FLOPPY "  Save" ) ) {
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
                // The 2D image is its own texture, so it can be copied
                // texture-for-texture (true WYSIWYG of the raster). The view
                // draws the quad V-flipped (physical +y up), so the raw texture
                // rows are upside down relative to the screen: flip them back
                // before writing, or the PNG would be mirrored vertically.
                path = uniqueExportPath(
                    exportDir( sys, ExportKind::Screenshot ),
                    exportFileName( "matrix", matrix_label, t_stamp, "image", "png" ) );
                const sf::Image shot = p.image.tex->copyToImage();
                const sf::Vector2u sz = shot.getSize();
                if ( sz.x > 0 && sz.y > 0 ) {
                    const std::size_t stride = (std::size_t)sz.x * 4u;
                    std::vector<std::uint8_t> flipped( stride * (std::size_t)sz.y );
                    const std::uint8_t* src = shot.getPixelsPtr();
                    for ( unsigned y = 0; y < sz.y; ++y )
                        std::memcpy( flipped.data() + (std::size_t)( sz.y - 1u - y ) * stride,
                                     src + (std::size_t)y * stride, stride );
                    sf::Image out( sz, flipped.data() );
                    ok = out.saveToFile( path );
                }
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
    };

    // --- toolbar: one flow of bubble/card items -----------------------------
    // A collapsed group is a bubble; an expanded group is its card, occupying the
    // bubble's slot so opening it does not move the other bubbles (they just shift
    // right, or wrap). The card's ✕ collapses it.
    toolbarBubbleBarBegin( expand_mode );
    auto item = [&]( const char* name, bool* flag, bool& just, ImVec2& pos, const char* icon,
                     const char* bubble_label, bool active, auto&& body ) {
        if ( !*flag ) {
            if ( toolbarBubble( icon, bubble_label, active ) ) {
                *flag = true;
                pos   = toolbarLastBubblePos();
                just  = true;
            }
        } else if ( inline_mode ) {
            toolbarCard( icon, name );
            body();
            if ( toolbarCardEnd() ) *flag = false;
        }
    };

    item( "Source", &p.card_source, just_src, pos_src, ICON_LAYER_GROUP, "Source##bb_src", false, body_source );
    if ( is_device_envelope ) {
        item( "Envelope", &p.card_envelope, just_env, pos_env, ICON_LOCATION_DOT, "Envelope##bb_env",
              p.env_enabled, body_envelope );
    }
    item( "Scale", &p.card_scale, just_scale, pos_scale, ICON_CHART_SIMPLE, "Scale##bb_scale", scale_active, body_scale );
    item( "View", &p.card_view, just_view, pos_view, ICON_EYE, "View##bb_view", view_active, body_view );
    item( "Interaction", &p.card_interaction, just_inter, pos_inter, ICON_SLIDERS, "Interaction##bb_inter",
          inter_active, body_interaction );
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
        item( "History region", &p.card_history, just_hist, pos_hist, ICON_CROP, "History##bb_hist",
              hist_active, body_history );
        item( "Track", &p.card_track, just_track, pos_track, ICON_NODES, "Track##bb_track", track_active, body_track );
    }
    item( "Export", &p.card_export, just_export, pos_export, ICON_DOWNLOAD, "Export##bb_export", false, body_export );
    toolbarBubbleBarEnd();

    // Floating-panel mode: render the open groups as detached panels instead.
    if ( !inline_mode ) {
        if ( p.card_source && panel_open( "Source", &p.card_source, just_src, pos_src ) ) {
            body_source(); endToolbarPanel();
        }
        if ( is_device_envelope && p.card_envelope && panel_open( "Envelope", &p.card_envelope, just_env, pos_env ) ) {
            body_envelope(); endToolbarPanel();
        }
        if ( p.card_scale && panel_open( "Scale", &p.card_scale, just_scale, pos_scale ) ) {
            body_scale(); endToolbarPanel();
        }
        if ( p.card_view && panel_open( "View", &p.card_view, just_view, pos_view ) ) {
            body_view(); endToolbarPanel();
        }
        if ( p.card_interaction && panel_open( "Interaction", &p.card_interaction, just_inter, pos_inter ) ) {
            body_interaction(); endToolbarPanel();
        }
        if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
            if ( p.card_history && panel_open( "History region", &p.card_history, just_hist, pos_hist ) ) {
                body_history(); endToolbarPanel();
            }
            if ( p.card_track && panel_open( "Track", &p.card_track, just_track, pos_track ) ) {
                body_track(); endToolbarPanel();
            }
        }
        if ( p.card_export && panel_open( "Export", &p.card_export, just_export, pos_export ) ) {
            body_export(); endToolbarPanel();
        }
    }

    // Opt-in recompute of a device-computed envelope. Explicit (dirty) or, when
    // following the sim, on a coarse cadence — never once per frame.
    if ( is_device_envelope && p.env_enabled ) {
        const Type::real want = p.env_follow_sim ? (Type::real)sys.p.t : (Type::real)p.env_time;
        const Type::real tmax = ( sys.t_max > 0.0 ) ? (Type::real)sys.t_max : (Type::real)1.0;
        const Type::real gate = std::max( (Type::real)1e-6, (Type::real)0.01 * tmax );
        if ( p.env_dirty || std::fabs( (double)want - (double)p.env_last_time ) >= (double)gate ) {
            ctx.env_editors.recomputeEnvelopeToMatrix( ctx, ctx.matrices[p.selected].name, want, p.env_status );
            p.env_last_time = (float)want;
            p.env_dirty     = false;
            p.needs_redraw  = true;
        }
    }

    // Line-cut component visibility / legend (only in 1D mode, complex matrices):
    // rendered through the shared segmented bar; the mask is a view over the
    // panel's show_*_curve bools (kept for layout persistence).
    if ( p.view_mode == MatrixPanel::ViewMode::LineCut && src_is_complex ) {
        const auto comps = standardComponents(); // |z|, |z|², Re, Im, arg, z
        const SegmentItem comp_items[] = {
            { comps[0].suffix, comps[0].col }, // |z|
            { comps[2].suffix, comps[2].col }, // Re
            { comps[3].suffix, comps[3].col }, // Im
            { comps[4].suffix, comps[4].col }, // arg
        };
        unsigned mask = linecutSegMaskFromBools( p );
        if ( segmentedMulti( "##lc_comp", comp_items, 4, mask ) )
            applyLinecutSegMask( p, mask );
        p.linecut_comp_mask = ( p.show_abs_curve ? CompAbs : 0u )
                            | ( p.show_re_curve  ? CompRe  : 0u )
                            | ( p.show_im_curve  ? CompIm  : 0u )
                            | ( p.show_arg_curve ? CompArg : 0u );
        attachTooltip( "Which components of the complex line cut are drawn (colours match the legend)" );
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
