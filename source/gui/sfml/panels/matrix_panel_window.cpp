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
#include "gui/panels/zone_tool.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/setup_window.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Snapshot of the settings a regenerate of the texture depends on.
 * @param[in] p [const MatrixPanel&] Panel whose display settings are captured.
 * @return [MatrixColorizeKey] Key holding the panel's current display settings.
 */
MatrixColorizeKey colorizeKey( const MatrixPanel& p ) {
    return MatrixColorizeKey{ (int)p.display_mode, p.colormap_idx, p.subsample_3d,
                        p.log_scale, p.use_manual_range, p.fft_shift, p.show_fine_levels,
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
 * @brief Drops down the registered matrices and selects one for the panel.
 * Unavailable matrices are listed greyed with the reason; a frozen result panel cannot change its source.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 * @param[in] id [const char*] ImGui id of the combo.
 * @param[in] width [float] Combo width in pixels; 0 sizes to the preview.
 */
void matrixPicker( GuiContext& ctx, MatrixPanel& p, const char* id, float width ) {
    const char* preview = ctx.matrices.validIndex( p.selected ) ? ctx.matrices[p.selected].label.c_str() : "---";
    ScopedDisabled lock( p.is_result );
    if ( width > 0.f ) ImGui::SetNextItemWidth( width );
    if ( !comboBegin( id, preview, width, true ) ) return;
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

/**
 * @brief Source section of the settings sidebar: which matrix and which component of it.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 * @param[in] info [const SourceInfo&] Facts about the current source.
 */
void sourceSection( GuiContext& ctx, MatrixPanel& p, const SourceInfo& info ) {
    if ( sectionBegin( "##mp_src", Icon::kSource, "Source" ) ) {
        RowOpts matrix_opts;
        if ( p.is_result ) {
            matrix_opts.state = RowState::Locked;
            matrix_opts.why   = "A frozen result panel keeps the matrix it was taken from.";
        }
        propertyRow( "Matrix", matrix_opts, [&]( float w ) {
            matrixPicker( ctx, p, "##matsel", w );
            return false;
        } );
        if ( info.complex ) {
            propertyRow( "Show", {}, [&]( float w ) {
                int mode_int = static_cast<int>( p.display_mode );
                ImGui::SetNextItemWidth( w );
                const bool changed = displayModeCombo( "##dmode", mode_int );
                if ( changed ) p.display_mode = static_cast<DisplayMode>( mode_int );
                return changed;
            } );
        }
    }
    sectionEnd();
}

/**
 * @brief Image / Line cut / 3D segmented switch of the header; disabled for a result panel that only holds its image.
 * @param[in,out] p [MatrixPanel&] Panel whose view mode is edited.
 * @param[in] info [const SourceInfo&] Facts about the current source.
 */
void viewModeSwitch( MatrixPanel& p, const SourceInfo& info ) {
    const SegmentItem items[] = { { "Image", Theme::accent() }, { "Line cut", Theme::accent() }, { "3D", Theme::accent() } };
    int               vm      = std::clamp( static_cast<int>( p.view_mode ), 0, 2 );
    ScopedDisabled    lock( p.is_result && !info.has_result_data );
    if ( segmentedSingle( "##hdr_viewmode", items, 3, vm ) ) p.view_mode = static_cast<MatrixPanel::ViewMode>( vm );
    if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) && p.is_result && !info.has_result_data )
        tooltipRich( "View", nullptr, "This result panel only holds the image." );
}

void rangeRow( GuiContext& ctx, const MatrixPanel& p );

/**
 * @brief Scale section of the settings sidebar: log scale, auto or fixed range, colormap.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the colormap store.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void scaleSection( GuiContext& ctx, MatrixPanel& p ) {
    if ( sectionBegin( "##mp_scale", Icon::kScale, "Scale & colormap" ) ) {
        propertyRow( "Log scale", { nullptr, RowState::Normal, "Display values on a log10 scale" },
                     [&]( float ) { return switchControl( "##log", p.log_scale ); } );
        propertyRow( "Range", { nullptr, RowState::Normal, "Auto fits the colormap to the data; Fixed locks it to the range below" },
                     [&]( float w ) {
                         static const char* kModes[] = { "Auto", "Fixed" };
                         int mode = p.use_manual_range ? 1 : 0;
                         const bool changed = choice( "##scale_mode", kModes, 2, mode, w );
                         if ( changed ) p.use_manual_range = mode == 1;
                         return changed;
                     } );
        if ( p.use_manual_range ) {
            NumberOpts o;
            o.fmt = "%.3e";
            propertyRow( "Min", {}, [&]( float w ) { return numberField( "##vmin", p.manual_min, w, o ); } );
            propertyRow( "Max", {}, [&]( float w ) { return numberField( "##vmax", p.manual_max, w, o ); } );
        }
        propertyRow( "Colormap", {}, [&]( float w ) {
            ImGui::SetNextItemWidth( w );
            return ctx.colormaps.combo( "##cmap", p.colormap_idx );
        } );
        rangeRow( ctx, p );
    }
    sectionEnd();
}

/**
 * @brief Whether the panel can show refinement zones: a live panel of a run that has zones.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the solver.
 * @param[in] p [const MatrixPanel&] Panel asked about.
 * @return [bool] true when the run's solver has refined levels and the panel is not a frozen result.
 */
bool zonesAvailable( GuiContext& ctx, const MatrixPanel& p ) {
    const Solver* solver = ctx.solverOrNull();
    return !p.is_result && solver && solver->zoneHierarchy();
}

/**
 * @brief View section of the settings sidebar: aspect, FFT shift, colorbar, axes, the max-history overlay, the refinement zone overlays and the reset action.
 * The Zones and Fine levels rows are disabled with the reason when the run has no zones (or the view is FFT-shifted, which the overlays do not follow).
 * @param[in,out] ctx [GuiContext&] GUI context supplying the solver.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void viewSection( GuiContext& ctx, MatrixPanel& p ) {
    if ( sectionBegin( "##mp_view", Icon::kView, "View" ) ) {
        propertyRow( "Square pixels", { nullptr, RowState::Normal, "Force square pixels (letterbox to N_c:N_r aspect ratio)" },
                     [&]( float ) { return switchControl( "##sq", p.square_aspect ); } );
        propertyRow( "FFT shift", { nullptr, RowState::Normal, "Remap indices so DC (k=0) is at the centre instead of the corners" },
                     [&]( float ) { return switchControl( "##fftsh", p.fft_shift ); } );
        if ( p.view_mode == MatrixPanel::ViewMode::Image2D ) {
            propertyRow( "Colorbar", { nullptr, RowState::Normal, "Show a colorbar legend on the right edge of the image" },
                         [&]( float ) { return switchControl( "##cb", p.show_colorbar ); } );
            propertyRow( "Axes", { nullptr, RowState::Normal, "Draw physical coordinate tick marks outside the image edges" },
                         [&]( float ) { return switchControl( "##at", p.show_axis_ticks ); } );
            propertyRow( "Max history", { nullptr, RowState::Normal, "Overlay a mini plot of the running maximum in the image corner" },
                         [&]( float ) { return switchControl( "##mh", p.show_max_history ); } );
            RowOpts zone_opts;
            const bool zones = zonesAvailable( ctx, p );
            if ( !zones || p.fft_shift ) {
                zone_opts.state = RowState::Disabled;
                zone_opts.why   = zones ? "Not available with FFT shift: the zone blocks are placed in the unshifted grid."
                                        : "Needs a live run with refinement zones (--zone).";
            }
            zone_opts.desc = "Outline every refinement zone block, one colour and label per level";
            const bool zones_off = zone_opts.state == RowState::Disabled;
            const auto zoneSwitch = [&]( const char* id, bool& stored ) {
                bool shown = !zones_off && stored;
                const bool changed = switchControl( id, shown ) && !zones_off;
                if ( changed ) stored = shown;
                return changed;
            };
            propertyRow( "Zones", zone_opts, [&]( float ) { return zoneSwitch( "##zn", p.show_zones ); } );
            zone_opts.desc = "Draw the refined levels at native resolution over the base image, on the same colour scale";
            propertyRow( "Fine levels", zone_opts, [&]( float ) { return zoneSwitch( "##fl", p.show_fine_levels ); } );
        }
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 8.f ) ) );
        if ( buttonSecondary( ICON_ROTATE_LEFT "  Reset view##rvbtn" ) ) {
            p.zoom_scale = 1.0f;
            p.pan_u = p.pan_v = 0.0f;
            p.request_3d_reset = true;
        }
        if ( ImGui::IsItemHovered() )
            tooltipRich( "Reset view", "Reset zoom, pan and (in 3D) the camera. Double-clicking the plot does the same." );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    }
    sectionEnd();
}

/**
 * @brief Zone tool controls: level picker, cost of the selected zone, Delete and the restart bar.
 * @param[in,out] ctx [GuiContext&] GUI context owning the staged zones.
 * @param[in,out] p [MatrixPanel&] Panel whose tool state is edited.
 */
void zoneToolBody( GuiContext& ctx, MatrixPanel& p ) {
    const ImVec4 accent = Theme::accent();
    ZoneStaging& zs     = ctx.windows.setup.zoneStaging( ctx );
    static const char* const names[] = { "x2", "x4", "x8" };
    ImGui::TextUnformatted( "Level" );
    for ( int lv = 1; lv <= 3; ++lv ) {
        ImGui::SameLine();
        bool on = p.zone.level == lv;
        ScopedDisabled lock( !zs.levelAvailable( lv ) );
        char id[24];
        std::snprintf( id, sizeof( id ), "%s##zone_lv%d", names[lv - 1], lv );
        if ( toggleChip( id, on, accent ) ) p.zone.level = lv;
    }
    attachTooltip( "Level of the zones the tool draws and edits.\nx4 needs an x2 zone to nest in, x8 needs an x4 zone." );

    const auto& zones = zs.zones();
    syncZoneSelection( p.zone, zones );
    if ( p.zone.selected >= 0 && p.zone.selected < static_cast<int>( zones.size() ) ) {
        ImGui::TextDisabled( "%s", zs.zoneCost( zones[p.zone.selected] ).c_str() );
        if ( ImGui::Button( "Delete##zone_del" ) ) (void)deleteSelectedZone( ctx, p.zone );
    } else
        ImGui::TextDisabled( "Drag on the image to add a zone." );
    ctx.windows.setup.renderZoneRestart( ctx );
}

/**
 * @brief Tools section body: arms exactly one of the topology, line, point and zone tools.
 * An armed Zone tool shows its level picker, the cost of the selected zone, the Delete action and the restart bar of the staged zones.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry and the staged zones.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void trackBody( GuiContext& ctx, MatrixPanel& p ) {
    const ImVec4 accent      = Theme::accent();
    const bool   valid_mat   = ctx.matrices.validIndex( p.selected );
    const bool   complex_mat = valid_mat && ctx.matrices[p.selected].isComplex();
    const bool   live        = !p.is_result && valid_mat;

    const auto armOnly = [&]( bool& tool ) {
        const bool on = tool;
        p.topology_tool = p.line_tool = p.point_tool = p.zone_tool = false;
        cancelZoneDrag( ctx, p.zone );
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
    sameLineOrWrap( ICON_CHART_LINE "  Line" );
    {
        ScopedDisabled lock( !live );
        if ( toggleChip( ICON_CHART_LINE "  Line##trk_line", p.line_tool, accent ) ) armOnly( p.line_tool );
    }
    attachTooltip( "Hover the image to preview a cut (line + data inset);\n"
                   "click to start tracking it. Pick the direction with X / Y." );
    if ( p.line_tool ) {
        sameLineOrWrap( "XY" );
        const SegmentItem axis_items[] = { { "X", accent }, { "Y", accent } };
        (void)segmentedSingle( "##trkaxis", axis_items, 2, p.line_axis );
        attachTooltip( "Line-cut direction: X cuts a column (plot along y),\nY cuts a row (plot along x)." );
    }
    sameLineOrWrap( ICON_CROSSHAIRS "  Point" );
    {
        ScopedDisabled lock( !live );
        if ( toggleChip( ICON_CROSSHAIRS "  Point##trk_point", p.point_tool, accent ) ) armOnly( p.point_tool );
    }
    attachTooltip( "Hover the image to preview the tracked value at the pixel;\n"
                   "click to start tracking it (same as right-click on the image)." );
    sameLineOrWrap( ICON_ZONES "  Zone" );
    const char* zone_why = nullptr;
    const bool  zone_ok  = live && zoneToolAvailable( ctx, p, zone_why );
    {
        ScopedDisabled lock( !zone_ok );
        if ( toggleChip( ICON_ZONES "  Zone##trk_zone", p.zone_tool, accent ) ) armOnly( p.zone_tool );
    }
    attachTooltip( zone_ok ? "Draw refinement zones on the image: drag to create, drag inside to move,\n"
                             "drag edges or corners to resize, Del removes the selection.\n"
                             "Edits are staged; apply them with Restart with new zones."
                           : zone_why );
    if ( p.zone_tool && zone_ok ) zoneToolBody( ctx, p );
}

/**
 * @brief Advanced section body: link, freeze, redraw rate, stride, line-cut options and the history region.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 */
void moreBody( MatrixPanel& p ) {
    const ImVec4 accent = Theme::accent();
    sectionHeader( "Update" );
    (void)toggleChip( "Link view##lnk", p.linked_zoom, accent );
    attachTooltip( p.linked_zoom
                   ? "Linked: zoom/pan changes propagate to all other linked panels. Click to unlink."
                   : "Link zoom/pan with other panels that also have this enabled" );
    sameLineOrWrap( "Unfreeze" );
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
        sameLineOrWrap( "Auto X  Auto Y" );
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
 * @brief Envelope section body: opt-in host evaluation of a device-computed envelope.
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
 * @brief Read-only range row of the Scale section: value range of the image and, for a result panel, its retained host memory.
 * @param[in] ctx [GuiContext&] GUI context supplying the total retained result memory.
 * @param[in] p [const MatrixPanel&] Panel whose range is shown.
 */
void rangeRow( GuiContext& ctx, const MatrixPanel& p ) {
    const std::string range = rangeText( p );
    if ( range.empty() ) return;
    propertyRow( "Data range", { nullptr, RowState::Normal, nullptr }, [&]( float ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( range.c_str() );
        return false;
    } );
    if ( ImGui::IsItemHovered() && p.is_result && p.retainedBytes() > 0 ) {
        const double mb_self  = (double)p.retainedBytes() / ( 1024.0 * 1024.0 );
        const double mb_total = (double)ctx.panels.retainedResultBytes() / ( 1024.0 * 1024.0 );
        tooltipRich( "Value range of the image",
                     ( std::to_string( p.result_N_c ) + "x" + std::to_string( p.result_N_r ) + ( p.result_is_complex ? " complex" : " real" ) +
                       ", retained " + std::to_string( (int)mb_self ) + " MB (all result panels " + std::to_string( (int)mb_total ) +
                       " MB). Close this panel to release it." ).c_str() );
    }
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

/**
 * @brief Tools section of the settings sidebar: the click tools for tracking (image view) and the line-cut components.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry.
 * @param[in,out] p [MatrixPanel&] Panel edited.
 * @param[in] info [const SourceInfo&] Facts about the current source.
 */
void toolsSection( GuiContext& ctx, MatrixPanel& p, const SourceInfo& info ) {
    const bool image = p.view_mode == MatrixPanel::ViewMode::Image2D;
    const bool cut   = p.view_mode == MatrixPanel::ViewMode::LineCut && info.complex;
    if ( !image && !cut ) return;
    if ( sectionBegin( "##mp_tools", Icon::kTools, "Tools", { image } ) ) {
        if ( image ) trackBody( ctx, p );
        if ( cut ) lineCutComponents( p );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    }
    sectionEnd();
}

}

void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p ) {
    if ( !p.open ) return;

    if ( const ImGuiID target = ctx.dock.targetFor( p.saved_dock_id, p.title.c_str() ) )
        ImGui::SetNextWindowDockID( target, ImGuiCond_Appearing );
    const SourceInfo info = inspectSource( ctx, p );
    EditorChrome     chrome;
    chrome.data.push_back( [&] { matrixPicker( ctx, p, "##hdr_matsel", 0.f ); } );
    chrome.data.push_back( [&] { viewModeSwitch( p, info ); } );
    chrome.actions.push_back( { "mp_save", Icon::kSave, "", "Save view: " + ( p.save_status_msg.empty() ? std::string( "write the current view to PNG (_image / _lines / _volume)" ) : p.save_status_msg ),
                                false, [&] { saveView( ctx, p ); } } );
    chrome.sidebar = [&] {
        CompactRows compact;
        sourceSection( ctx, p, info );
        scaleSection( ctx, p );
        viewSection( ctx, p );
        toolsSection( ctx, p, info );
        if ( info.device_envelope && sectionBegin( "##mp_env", Icon::kSource, "Envelope preview" ) ) envelopeBody( ctx, p );
        if ( info.device_envelope ) sectionEnd();
        if ( sectionBegin( "##mp_adv", Icon::kSettings, "Advanced", { false } ) ) moreBody( p );
        sectionEnd();
    };
    chrome.sidebar_default_open = true;
    setEditorChrome( std::move( chrome ) );
    p.visible = beginWindow( ctx, p.title.c_str(), &p.open, 0, WindowSize::Medium );
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() )
        p.saved_dock_id = dock_id;

    renderMatrixPanelBody( ctx, p );

    endWindow();
}

void renderMatrixPlaceholderWindow( GuiContext& ctx ) {
    if ( const ImGuiID target = ctx.dock.targetFor( 0, kMatrixPlaceholderWindowId ) )
        ImGui::SetNextWindowDockID( target, ImGuiCond_Appearing );
    if ( beginWindow( ctx, kMatrixPlaceholderWindowId, nullptr, 0, WindowSize::Medium ) &&
         emptyState( Icon::kMatrix, "No run yet. Launch the configured run to see its matrices here.", "Launch" ) )
        ctx.windows.setup.requestLaunch( ctx );
    endWindow();
}

void renderMatrixPanelBody( GuiContext& ctx, MatrixPanel& p ) {
    const SourceInfo  info       = inspectSource( ctx, p );

    if ( info.device_envelope && p.env_enabled ) refreshDeviceEnvelope( ctx, p );

    const MatrixColorizeKey key_now = colorizeKey( p );
    const bool              changed = !( key_now == p.colorize_key );
    p.colorize_key                  = key_now;
    if ( p.is_result ) {
        if ( changed ) p.result_dirty = true;
        ctx.panels.refreshResultIfDirty( ctx, p );
    } else if ( changed ) {
        p.needs_redraw = true;
    }

    ImVec2 avail = ImGui::GetContentRegionAvail();
    if ( ctx.capturing ) avail.y = std::min( avail.y, avail.x );
    if ( p.view_mode == MatrixPanel::ViewMode::Image2D )
        renderMatrixPanelImage2D( ctx, p, avail );
    else if ( p.view_mode == MatrixPanel::ViewMode::LineCut )
        renderMatrixPanelLineCut( ctx, p, avail );
    else
        renderMatrixPanelSurface3D( ctx, p );
}

}

#endif
