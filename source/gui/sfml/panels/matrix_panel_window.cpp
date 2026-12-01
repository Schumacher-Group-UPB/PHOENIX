/**
 * @file matrix_panel_window.cpp
 * @brief The matrix panel window: frame, compact toolbar and view-mode dispatch.
 */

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
#include "gui/core/dock_layout.hpp"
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
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Everything that feeds the transform and colormap pipeline.
 * A result panel re-renders from its retained host buffer, a full pass over N² values, so that pass
 * is repeated only when one of these actually changed during this frame's toolbar.
 */
struct ColorizeKey {
    int    mode = 0, cmap = 0, stride = 0; ///< Display mode, colormap index and subsample stride.
    bool   log = false, manual = false, shift = false; ///< Log-scale, manual-range and fft-shift flags.
    double mn = 0.0, mx = 0.0; ///< Manual range minimum and maximum.
    /**
     * @brief Member-wise equality over every field.
     * @return [bool] true when every field matches.
     */
    bool operator==( const ColorizeKey& ) const = default;
};

/**
 * @brief Snapshot of the settings a regenerate of the texture depends on.
 * @param[in] p [const MatrixPanel&] Panel whose display settings are captured.
 * @return [ColorizeKey] Key holding the panel's current display settings.
 */
ColorizeKey colorizeKey( const MatrixPanel& p ) {
    return ColorizeKey{ (int)p.display_mode, p.colormap_idx, p.subsample_3d,
                        p.log_scale, p.use_manual_range, p.fft_shift,
                        p.manual_min, p.manual_max };
}

/**
 * @brief Packs the line-cut component bools into the segmented bar's mask, in Abs/Re/Im/Arg order.
 * Layout persistence serialises the individual bools, so the segmented bar adapts to them rather
 * than the other way round.
 * @param[in] p [const MatrixPanel&] Panel whose curve visibility flags are read.
 * @return [unsigned] Bit 0 abs, bit 1 re, bit 2 im, bit 3 arg; set when the curve is shown.
 */
unsigned linecutSegMaskFromBools( const MatrixPanel& p ) {
    unsigned mask = 0;
    if ( p.show_abs_curve ) mask |= 1u << 0;
    if ( p.show_re_curve  ) mask |= 1u << 1;
    if ( p.show_im_curve  ) mask |= 1u << 2;
    if ( p.show_arg_curve ) mask |= 1u << 3;
    return mask;
}

/**
 * @brief Writes the segmented bar's mask back into the line-cut component bools.
 * @param[in,out] p [MatrixPanel&] Panel whose curve visibility flags are written.
 * @param[in] mask [unsigned] Mask in the layout of linecutSegMaskFromBools().
 */
void applyLinecutSegMask( MatrixPanel& p, unsigned mask ) {
    p.show_abs_curve = ( mask & ( 1u << 0 ) ) != 0;
    p.show_re_curve  = ( mask & ( 1u << 1 ) ) != 0;
    p.show_im_curve  = ( mask & ( 1u << 2 ) ) != 0;
    p.show_arg_curve = ( mask & ( 1u << 3 ) ) != 0;
}

/**
 * @brief Read-only facts about the panel's source that several toolbar sections need.
 */
struct SourceInfo {
    bool complex         = false; ///< The source matrix holds complex values.
    bool has_result_data = false; ///< A result panel has retained host data (so line cut and 3D are available).
    bool device_envelope = false; ///< The source is an envelope slot the solver evaluates inside its kernel.
};

/**
 * @brief Inspects the panel's source matrix.
 * @param[in] ctx [GuiContext&] GUI context supplying the matrix and envelope registries.
 * @param[in] p [const MatrixPanel&] Panel whose source is inspected.
 * @return [SourceInfo] The facts, see SourceInfo.
 */
SourceInfo inspectSource( GuiContext& ctx, const MatrixPanel& p ) {
    SourceInfo info;
    info.complex = p.is_result ? p.result_is_complex
                               : ( ctx.matrices.validIndex( p.selected ) && ctx.matrices[p.selected].isComplex() );
    info.has_result_data = p.result_N_c > 0 && p.result_N_r > 0;
    if ( p.is_result || !ctx.matrices.validIndex( p.selected ) ) return info;
    const std::string& nm = ctx.matrices[p.selected].name;
    for ( int i = 0; i < ctx.envelopes.count(); i++ ) {
        const auto& d = ctx.envelopes[i];
        if ( d.label == nm && d.source_env && d.source_env->resolvedComputeMode() == Envelope::ComputeMode::Device ) {
            info.device_envelope = true;
            break;
        }
    }
    return info;
}

/**
 * @brief Source popover: which matrix, which component of it, and the view kind (image, line cut, 3D).
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 * @param[in] info [const SourceInfo&] Facts about the current source.
 */
void sourceBody( GuiContext& ctx, MatrixPanel& p, const SourceInfo& info ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Matrix" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldXl() );
    const char* preview = ctx.matrices.validIndex( p.selected ) ? ctx.matrices[p.selected].label.c_str() : "---";
    {
        ScopedDisabled lock( p.is_result );
        if ( ImGui::BeginCombo( "##matsel", preview ) ) {
            for ( int i = 0; i < ctx.matrices.count(); i++ ) {
                const auto& d        = ctx.matrices[i];
                const bool  disabled = !d.available;
                if ( disabled ) ImGui::BeginDisabled();
                const bool sel = ( p.selected == i );
                if ( ImGui::Selectable( d.label.c_str(), sel ) ) {
                    p.selected     = i;
                    p.needs_redraw = true;
                    p.title        = d.label + "###view_" + std::to_string( p.panel_id );
                }
                if ( disabled ) {
                    ImGui::EndDisabled();
                    if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                        showTooltipf( "Not active in this simulation (enable with matching CLI flag)" );
                }
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }

    if ( info.complex ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Show" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        int mode_int = static_cast<int>( p.display_mode );
        if ( displayModeCombo( "##dmode", mode_int ) ) p.display_mode = static_cast<DisplayMode>( mode_int );
        attachTooltip( "Which part of the complex value is drawn" );
    }

    static const char* view_labels[] = { "Image", "Line cut", "3D" };
    int vm = std::clamp( static_cast<int>( p.view_mode ), 0, (int)std::size( view_labels ) - 1 );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "View as" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldMd() );
    if ( ImGui::BeginCombo( "##viewmode", view_labels[vm] ) ) {
        for ( int i = 0; i < (int)std::size( view_labels ); i++ ) {
            const bool item_disabled = p.is_result && !info.has_result_data && ( i != (int)MatrixPanel::ViewMode::Image2D );
            if ( item_disabled ) ImGui::BeginDisabled();
            const bool sel = ( vm == i );
            if ( ImGui::Selectable( view_labels[i], sel ) ) p.view_mode = static_cast<MatrixPanel::ViewMode>( i );
            if ( sel ) ImGui::SetItemDefaultFocus();
            if ( item_disabled ) ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }
}

/**
 * @brief Scale popover: log scale, auto or fixed range, colormap.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the colormap store.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void scaleBody( GuiContext& ctx, MatrixPanel& p ) {
    (void)toggleChip( "Log##log", p.log_scale, Theme::accent() );
    attachTooltip( "Display values on a log10 scale" );

    ImGui::SameLine();
    static const char* k_range_modes[] = { "Auto range", "Fixed range" };
    int range_mode = p.use_manual_range ? 1 : 0;
    ImGui::SetNextItemWidth( Layout::fieldLg() );
    if ( ImGui::Combo( "##scale_mode", &range_mode, k_range_modes, 2 ) ) p.use_manual_range = ( range_mode == 1 );
    attachTooltip( "Auto fits the colormap to the data; Fixed locks it to the range below" );

    if ( p.use_manual_range ) {
        float vmin = (float)p.manual_min;
        float vmax = (float)p.manual_max;
        bool  range_changed = inlineFloat( "min", "##mp_vmin", &vmin, Layout::fieldMd(), "%.3e" );
        ImGui::SameLine();
        range_changed |= inlineFloat( "max", "##mp_vmax", &vmax, Layout::fieldMd(), "%.3e" );
        if ( range_changed ) {
            p.manual_min = (double)vmin;
            p.manual_max = (double)vmax;
        }
    }

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Colormap" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldLg() );
    ctx.colormaps.combo( "##cmap", p.colormap_idx );
}

/**
 * @brief View popover: aspect, FFT shift, colorbar, axes, the max-history overlay and the reset action.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void viewBody( MatrixPanel& p ) {
    const ImVec4 accent = Theme::accent();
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
        ImGui::SameLine();
        (void)toggleChip( "Max history##mh", p.show_max_history, accent );
        attachTooltip( "Overlay a mini plot of the running maximum in the image corner" );
    }
    if ( ghostButton( ICON_ROTATE_LEFT "  Reset view##rvbtn" ) ) {
        p.zoom_scale = 1.0f;
        p.pan_u = p.pan_v = 0.0f;
        p.request_3d_reset = true;
    }
    attachTooltip( "Reset zoom, pan and (in 3D) the camera. Double-clicking the plot does the same." );
}

/**
 * @brief Track popover: arms exactly one of the topology, line and point tools.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void trackBody( GuiContext& ctx, MatrixPanel& p ) {
    const ImVec4 accent      = Theme::accent();
    const bool   valid_mat   = ctx.matrices.validIndex( p.selected );
    const bool   complex_mat = valid_mat && ctx.matrices[p.selected].isComplex();
    const bool   live        = !p.is_result && valid_mat;

    const auto armOnly = [&]( bool& tool ) {
        const bool on = tool;
        p.topology_tool = p.line_tool = p.point_tool = false;
        p.history_region_pick = false;
        p.topology_dragging   = false;
        p.region_dragging     = false;
        tool = on;
    };

    {
        ScopedDisabled lock( !live || !complex_mat || p.fft_shift );
        if ( toggleChip( ICON_PROJECT "  Topology##trk_topo", p.topology_tool, accent ) ) armOnly( p.topology_tool );
    }
    attachTooltip( "Drag on the image: press at the centre, drag out to the radius.\n"
                   "A click without dragging tracks the whole matrix.\n"
                   "(Needs a complex matrix, no FFT-shift.)" );
    ImGui::SameLine();
    {
        ScopedDisabled lock( !live );
        if ( toggleChip( ICON_CHART_LINE "  Line##trk_line", p.line_tool, accent ) ) armOnly( p.line_tool );
    }
    attachTooltip( "Hover the image to preview a cut (line + data inset);\n"
                   "click to start tracking it. Pick the direction with X / Y." );
    if ( p.line_tool ) {
        ImGui::SameLine();
        const SegmentItem axis_items[] = { { "X", accent }, { "Y", accent } };
        (void)segmentedSingle( "##trkaxis", axis_items, 2, p.line_axis );
        attachTooltip( "Line-cut direction: X cuts a column (plot along y),\nY cuts a row (plot along x)." );
    }
    ImGui::SameLine();
    {
        ScopedDisabled lock( !live );
        if ( toggleChip( ICON_CROSSHAIRS "  Point##trk_point", p.point_tool, accent ) ) armOnly( p.point_tool );
    }
    attachTooltip( "Hover the image to preview the tracked value at the pixel;\n"
                   "click to start tracking it (same as right-click on the image)." );
}

/**
 * @brief Label of the Track popover: names the armed tool so the toolbar shows the pending click action.
 * @param[in] p [const MatrixPanel&] Panel whose tools are inspected.
 * @return [const char*] "Track" or "Track: <tool>".
 */
const char* trackLabel( const MatrixPanel& p ) {
    if ( p.topology_tool ) return "Track: topology";
    if ( p.line_tool ) return "Track: line";
    if ( p.point_tool ) return "Track: point";
    return "Track";
}

/**
 * @brief More popover: link, freeze, redraw rate, stride, line-cut options and the history region.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void moreBody( MatrixPanel& p ) {
    const ImVec4 accent = Theme::accent();
    sectionHeader( "Update" );
    (void)toggleChip( "Link view##lnk", p.linked_zoom, accent );
    attachTooltip( p.linked_zoom
                   ? "Linked: zoom/pan changes propagate to all other linked panels. Click to unlink."
                   : "Link zoom/pan with other panels that also have this enabled" );
    ImGui::SameLine();
    {
        ScopedDisabled lock( p.is_result );
        (void)toggleChip( p.frozen ? "Unfreeze##frz" : "Freeze##frz", p.frozen, accent );
    }
    attachTooltip( p.is_result ? "Result panel: the run that produced it has ended."
                  : p.frozen   ? "Panel frozen: GPU updates paused. Click to resume."
                               : "Freeze this panel at its current state while others keep updating" );
    {
        ScopedDisabled lock( p.is_result );
        (void)inlineInt( "Redraw every", "##dl", &p.download_every, 1, 32, Layout::fieldXs() );
    }
    p.download_every = std::max( 1, p.download_every );
    attachTooltip( "Redraw this panel every Nth published frame \xe2\x80\x94 1 = every solver output tick" );

    if ( p.view_mode != MatrixPanel::ViewMode::LineCut ) {
        (void)inlineInt( "Detail stride", "##3ds", &p.subsample_3d, 1, 64, Layout::fieldXs() );
        attachTooltip( "Display every N-th row/column: the panel texture is built at 1/N resolution\n"
                       "(1 = full detail, higher = smaller texture and faster redraw)" );
    } else {
        (void)toggleChip( "Minimap##lcmini", p.linecut_minimap, accent );
        attachTooltip( "Corner minimap on the line cut showing the picked cut" );
        ImGui::SameLine();
        const SegmentItem auto_items[] = { { "Auto X", accent }, { "Auto Y", accent } };
        unsigned          follow = ( p.linecut_follow.x ? 1u : 0u ) | ( p.linecut_follow.y ? 2u : 0u );
        if ( segmentedMulti( "##lc_auto", auto_items, 2, follow ) ) {
            p.linecut_follow.x = ( follow & 1u ) != 0;
            p.linecut_follow.y = ( follow & 2u ) != 0;
        }
        attachTooltip( "Auto-fit each line-cut axis to the newest data" );
    }

    if ( p.view_mode != MatrixPanel::ViewMode::Image2D ) return;
    sectionHeader( "History region" );
    {
        ScopedDisabled lock( p.is_result );
        (void)toggleChip( p.history_region_pick ? "Cancel pick##hr_pick" : "Pick region##hr_pick", p.history_region_pick,
                          accent );
    }
    attachTooltip( "Drag on the image to select the sub-rectangle that --process output matrices records.\n"
                   "The selection is used for history output and the History panel." );
    ImGui::SameLine();
    (void)toggleChip( "Show region##hr_show", p.show_history_region, accent );
    attachTooltip( "Stop drawing the selection overlay. The region itself is kept." );
}

/**
 * @brief Envelope popover: opt-in host evaluation of a device-computed envelope.
 * @param[in] ctx [GuiContext&] GUI context supplying the system (end time, current time).
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void envelopeBody( GuiContext& ctx, MatrixPanel& p ) {
    auto&       sys  = ctx.system();
    const float tmax = ( sys.t_max > 0.0 ) ? (float)sys.t_max : 1.f;
    (void)toggleChip( "Enable##envrec_en", p.env_enabled, Theme::accent() );
    attachTooltip( "Evaluate this device-computed envelope on the host and upload it\n"
                   "so the panel can show it. Off by default: the solver computes the\n"
                   "envelope inside its kernel and never reads this matrix, so maintaining\n"
                   "it would be a redundant second evaluation." );
    if ( !p.env_enabled ) {
        ImGui::TextDisabled( "Computed on the device; enable to preview it here." );
        return;
    }
    ImGui::SameLine();
    (void)toggleChip( "Follow sim t##envrec_follow", p.env_follow_sim, Theme::accent() );
    attachTooltip( "Re-evaluate at the live simulation time as the run advances." );

    ImGui::SetNextItemWidth( Layout::fieldLg() );
    float t = p.env_follow_sim ? (float)sys.p.t : p.env_time;
    if ( ImGui::SliderFloat( "##envrec_t", &t, 0.f, tmax, "t = %.4g ps" ) ) {
        p.env_time       = t;
        p.env_follow_sim = false;
        p.env_dirty      = true;
    }
    attachTooltip( "Evaluation time (0 .. t_max). Drag to scrub the moving envelope." );
    ImGui::SameLine();
    if ( accentButton( "Recompute##envrec_go" ) ) p.env_dirty = true;
    attachTooltip( "%s", p.env_status.empty() ? "Host-evaluate the envelope at the chosen time and upload it."
                                              : p.env_status.c_str() );
}

/**
 * @brief Saves the current view as a PNG in the screenshot export directory and records the outcome in the panel.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the system and window capture.
 * @param[in,out] p [MatrixPanel&] Panel saved; its save status message is updated.
 */
void saveView( GuiContext& ctx, MatrixPanel& p ) {
    auto&       sys = ctx.system();
    std::string matrix_label;
    if ( p.is_result )
        matrix_label = p.result_label;
    else if ( ctx.matrices.validIndex( p.selected ) )
        matrix_label = ctx.matrices[p.selected].label;
    const double t_stamp = p.is_result ? p.result_t : (double)sys.p.t;
    bool         ok      = false;
    std::string  path;
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D && p.image.tex ) {
        path = uniqueExportPath( exportDir( sys, ExportKind::Screenshot ),
                                 exportFileName( "matrix", matrix_label, t_stamp, "image", "png" ) );
        const sf::Image    shot = p.image.tex->copyToImage();
        const sf::Vector2u sz   = shot.getSize();
        if ( sz.x > 0 && sz.y > 0 ) {
            const std::size_t         stride = (std::size_t)sz.x * 4u;
            std::vector<std::uint8_t> flipped( stride * (std::size_t)sz.y );
            const std::uint8_t*       src = shot.getPixelsPtr();
            for ( unsigned y = 0; y < sz.y; ++y )
                std::memcpy( flipped.data() + (std::size_t)( sz.y - 1u - y ) * stride, src + (std::size_t)y * stride,
                             stride );
            sf::Image out( sz, flipped.data() );
            ok = out.saveToFile( path );
        }
    } else {
        const char* kind = ( p.view_mode == MatrixPanel::ViewMode::LineCut ) ? "lines" : "volume";
        path             = saveWindowPng( ctx, "matrix", matrix_label, kind, t_stamp );
        ok               = !path.empty();
    }
    p.save_status_msg = ok ? ( "Saved: " + path ) : ( "ERROR: could not write " + path );
}

/**
 * @brief Text of the value-range readout, or empty when the panel has no range yet.
 * @param[in] p [const MatrixPanel&] Panel whose range is read.
 * @return [std::string] "min - max" through formatValue().
 */
std::string rangeText( const MatrixPanel& p ) {
    double lo = 0.0, hi = 0.0;
    if ( p.is_result && p.result_range_valid ) {
        lo = p.result_vmin;
        hi = p.result_vmax;
    } else if ( !p.hist_min.empty() ) {
        lo = p.hist_min.back();
        hi = p.hist_max.back();
    } else {
        return {};
    }
    return formatValue( lo, Unit::Kind::Amplitude, false ) + " \xe2\x80\x93 " +
           formatValue( hi, Unit::Kind::Amplitude, false );
}

/**
 * @brief Draws the compact toolbar row: popovers on the left, save and the value range on the right.
 * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 * @param[in] info [const SourceInfo&] Facts about the current source.
 */
void renderPanelToolbar( GuiContext& ctx, MatrixPanel& p, const SourceInfo& info ) {
    windowToolbarBegin();
    const std::string source_label =
        ctx.matrices.validIndex( p.selected ) ? ctx.matrices[p.selected].label : std::string( "Source" );
    toolbarPopover( "src", ICON_LAYER_GROUP, source_label.c_str(), [&] { sourceBody( ctx, p, info ); },
                    ToolbarSide::Left, "Matrix, component and view kind" );
    if ( info.device_envelope )
        toolbarPopover( "env", ICON_LOCATION_DOT, "Envelope", [&] { envelopeBody( ctx, p ); }, ToolbarSide::Left,
                        "Preview a device-computed envelope" );
    toolbarPopover( "scale", ICON_CHART_SIMPLE, "Scale", [&] { scaleBody( ctx, p ); }, ToolbarSide::Left,
                    "Log scale, value range, colormap" );
    toolbarPopover( "view", ICON_EYE, "View", [&] { viewBody( p ); }, ToolbarSide::Left,
                    "Aspect, FFT shift, colorbar, axes" );
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D )
        toolbarPopover( "track", ICON_NODES, trackLabel( p ), [&] { trackBody( ctx, p ); }, ToolbarSide::Left,
                        "Track a point, line cut or vortex region by clicking on the image" );
    toolbarPopover( "more", ICON_SLIDERS, "More", [&] { moreBody( p ); }, ToolbarSide::Left,
                    "Linking, freezing, redraw rate, history region" );

    const float left_end  = ImGui::GetItemRectMax().x;
    const float right_end = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
    if ( toolbarButton( ICON_FLOPPY, "Save##mpsave", nullptr, ToolbarSide::Right ) ) saveView( ctx, p );
    if ( ImGui::IsItemHovered() )
        showTooltipf( "%s", p.save_status_msg.empty() ? "Save current view to PNG (_image / _lines / _volume)"
                                                      : p.save_status_msg.c_str() );
    const std::string range = rangeText( p );
    if ( !range.empty() && left_end + ImGui::CalcTextSize( range.c_str() ).x + Layout::px( 120.f ) < right_end ) {
        toolbarLabel( range.c_str(), ToolbarSide::Right );
        if ( p.is_result && p.retainedBytes() > 0 ) {
            const double mb_self  = (double)p.retainedBytes() / ( 1024.0 * 1024.0 );
            const double mb_total = (double)ctx.panels.retainedResultBytes() / ( 1024.0 * 1024.0 );
            attachTooltip( "Value range of the image.\nRetained in host memory: %d\xc3\x97%d %s, %.1f MB "
                           "(all result panels: %.1f MB). Close this panel to release it.",
                           p.result_N_c, p.result_N_r, p.result_is_complex ? "complex" : "real", mb_self, mb_total );
        } else {
            attachTooltip( "Value range of the image" );
        }
    }
    windowToolbarEnd();
}

/**
 * @brief Re-evaluates a device-computed envelope into its host matrix when its time moved enough or was requested.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the envelope editors and matrices.
 * @param[in,out] p [MatrixPanel&] Panel whose envelope preview state is updated.
 */
void refreshDeviceEnvelope( GuiContext& ctx, MatrixPanel& p ) {
    auto&            sys  = ctx.system();
    const Type::real want = p.env_follow_sim ? (Type::real)sys.p.t : (Type::real)p.env_time;
    const Type::real tmax = ( sys.t_max > 0.0 ) ? (Type::real)sys.t_max : (Type::real)1.0;
    const Type::real gate = std::max( (Type::real)1e-6, (Type::real)0.01 * tmax );
    if ( !p.env_dirty && std::fabs( (double)want - (double)p.env_last_time ) < (double)gate ) return;
    ctx.env_editors.recomputeEnvelopeToMatrix( ctx, ctx.matrices[p.selected].name, want, p.env_status );
    p.env_last_time = (float)want;
    p.env_dirty     = false;
    p.needs_redraw  = true;
}

/**
 * @brief Line-cut component selector (Abs, Re, Im, Arg), drawn under the toolbar for complex line cuts.
 * @param[in,out] p [MatrixPanel&] Panel whose curve visibility flags and mask are updated.
 */
void lineCutComponents( MatrixPanel& p ) {
    const auto        comps = standardComponents();
    const SegmentItem comp_items[] = {
        { comps[0].suffix, comps[0].col }, { comps[2].suffix, comps[2].col },
        { comps[3].suffix, comps[3].col }, { comps[4].suffix, comps[4].col },
    };
    unsigned mask = linecutSegMaskFromBools( p );
    if ( segmentedMulti( "##lc_comp", comp_items, 4, mask ) ) applyLinecutSegMask( p, mask );
    p.linecut_comp_mask = ( p.show_abs_curve ? CompAbs : 0u ) | ( p.show_re_curve ? CompRe : 0u ) |
                          ( p.show_im_curve ? CompIm : 0u ) | ( p.show_arg_curve ? CompArg : 0u );
    attachTooltip( "Which components of the complex line cut are drawn (colours match the legend)" );
}

}

void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.open ) return;

    if ( const ImGuiID target = ctx.dock.targetFor( p.saved_dock_id, p.title.c_str() ) )
        ImGui::SetNextWindowDockID( target, ImGuiCond_Appearing );
    p.visible = beginWindow( ctx, p.title.c_str(), &p.open, 0, WindowSize::Medium );
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() )
        p.saved_dock_id = dock_id;

    renderMatrixPanelBody( ctx, p );

    endWindow();
}

void renderMatrixPanelBody( GuiContext& ctx, MatrixPanel& p ) {
    const ColorizeKey key_before = colorizeKey( p );
    const SourceInfo  info       = inspectSource( ctx, p );

    renderPanelToolbar( ctx, p, info );

    if ( info.device_envelope && p.env_enabled ) refreshDeviceEnvelope( ctx, p );

    if ( p.view_mode == MatrixPanel::ViewMode::LineCut && info.complex ) lineCutComponents( p );

    if ( p.is_result ) {
        if ( !( colorizeKey( p ) == key_before ) ) p.result_dirty = true;
        ctx.panels.refreshResultIfDirty( ctx, p );
    } else if ( !( colorizeKey( p ) == key_before ) ) {
        p.needs_redraw = true;
    }

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D )
        renderMatrixPanelImage2D( ctx, p, avail );
    else if ( p.view_mode == MatrixPanel::ViewMode::LineCut )
        renderMatrixPanelLineCut( ctx, p, avail );
    else
        renderMatrixPanelSurface3D( ctx, p );
}

}

#endif
