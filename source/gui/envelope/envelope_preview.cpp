/**
 * @file envelope_preview.cpp
 * @brief The envelope preview: the header view switch and sidebar sections, the temporal plot, the spatial canvas and the Envelope View window.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "solver/solver.hpp"
#include "system/envelope.hpp"
#include "gui/render/grid_sampling.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/rail_tabs.hpp"
#include "gui/windows/properties_window.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/zoom_pan.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Content of the spatial View section: component, colormap, scale, range, evaluation time and the zoom reset.
 * Every change marks the panel's preview dirty so the image is rebuilt once on the next frame.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps and the simulation time.
 * @param[in,out] p [EnvelopeEditorPanel&] Panel whose preview options are edited.
 * @param[in] is_complex_target [bool] The target matrix is complex, so the component selector is shown.
 */
void spatialViewRows( GuiContext& ctx, EnvelopeEditorPanel& p, bool is_complex_target ) {
    if ( is_complex_target ) {
        propertyRow( "Show", {}, [&]( float w ) {
            int mode_int = (int)p.preview_mode;
            ImGui::SetNextItemWidth( w );
            if ( !displayModeCombo( "##previewmode", mode_int ) ) return false;
            p.preview_mode  = (DisplayMode)mode_int;
            p.preview_dirty = true;
            return true;
        } );
    }
    propertyRow( "Colormap", {}, [&]( float w ) {
        ImGui::SetNextItemWidth( w );
        const bool changed = ctx.colormaps.combo( "##envpcmap", p.colormap_idx );
        if ( changed ) p.preview_dirty = true;
        return changed;
    } );
    if ( propertyRow( "Log scale", { nullptr, RowState::Normal, "Display values on a log10 scale" },
                      [&]( float ) { return switchControl( "##envplog", p.log_scale ); } ) )
        p.preview_dirty = true;
    propertyRow( "Range", { nullptr, RowState::Normal, "Auto fits the colormap to the data; Fixed locks it to the range below" },
                 [&]( float w ) {
                     static const char* kModes[] = { "Auto", "Fixed" };
                     int                mode     = p.use_manual_range ? 1 : 0;
                     const bool         changed  = choice( "##envpfr", kModes, 2, mode, w );
                     if ( changed ) {
                         p.use_manual_range = mode == 1;
                         p.preview_dirty    = true;
                     }
                     return changed;
                 } );
    if ( p.use_manual_range ) {
        NumberOpts o;
        o.fmt = "%.3e";
        if ( propertyRow( "Min", {}, [&]( float w ) { return numberField( "##envpmin", p.manual_min, w, o ); } ) ) p.preview_dirty = true;
        if ( propertyRow( "Max", {}, [&]( float w ) { return numberField( "##envpmax", p.manual_max, w, o ); } ) ) p.preview_dirty = true;
    }

    if ( propertyRow( "Weight by time",
                      { nullptr, RowState::Normal,
                        "Preview the superposition the simulation sees: each temporal group is weighted by its temporal envelope at a chosen time. Off = static sum of the raw spatial parts (all groups weight 1)." },
                      [&]( float ) { return switchControl( "##envptime", p.preview_time_mode ); } ) )
        p.preview_dirty = true;
    if ( p.preview_time_mode ) {
        auto&       sys  = ctx.system();
        const float tmax = (float)( sys.t_max > 0.0 ? sys.t_max : 1.0 );
        if ( p.preview_follow_sim ) p.preview_time = (float)sys.p.t;
        p.preview_time = std::clamp( p.preview_time, 0.f, tmax );
        RowOpts to;
        to.unit = Unit::kPs;
        to.span = true;
        to.desc = "Preview time from 0 to t_max. With a movement this is the envelope's position at that time.";
        if ( propertyRow( "Time", to, [&]( float w ) {
                 ImGui::SetNextItemWidth( w );
                 return ImGui::SliderFloat( "##envpt", &p.preview_time, 0.f, tmax, "%.4g" );
             } ) ) {
            p.preview_follow_sim = false;
            p.preview_dirty      = true;
        }
        if ( propertyRow( "Follow run", { nullptr, RowState::Normal, "Track the live simulation time." },
                          [&]( float ) { return switchControl( "##envptfollow", p.preview_follow_sim ); } ) )
            p.preview_dirty = true;
    }

    ImGui::Dummy( ImVec2( 0.f, Layout::px( 8.f ) ) );
    if ( buttonSecondary( ICON_ROTATE_LEFT "  Reset view##envrv" ) ) {
        p.zoom_scale = 1.f;
        p.pan_u = p.pan_v = 0.f;
    }
    if ( ImGui::IsItemHovered() ) tooltipRich( "Reset view", "Reset zoom and pan. Double-clicking the image does the same." );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
}

/**
 * @brief Content of the temporal Axis section: time range, visible curves, per-component curves and sample count.
 * @param[in] sys [const SystemParameters&] System supplying dt and the end time for the sample cap.
 * @param[in,out] p [EnvelopeEditorPanel&] Panel whose temporal options are edited.
 */
void temporalAxisRows( const SystemParameters& sys, EnvelopeEditorPanel& p ) {
    (void)propertyRow( "Auto range", { nullptr, RowState::Normal, "Fit the time axis to the extent of the components." },
                       [&]( float ) { return switchControl( "##tpauto", p.temporal_auto_range ); } );
    if ( !p.temporal_auto_range ) {
        double lo = p.temporal_t_lo, hi = p.temporal_t_hi;
        RowOpts o;
        o.unit = Unit::kPs;
        if ( propertyRow( "From", o, [&]( float w ) { return numberField( "##tplo", lo, w ); } ) ) p.temporal_t_lo = (float)lo;
        if ( propertyRow( "To", o, [&]( float w ) { return numberField( "##tphi", hi, w ); } ) ) p.temporal_t_hi = (float)hi;
    }
    propertyRow( "Curves", { nullptr, RowState::Normal, "Which parts are drawn. Sum overlays the complex sum of all components' temporal envelopes." },
                 [&]( float ) {
                     const SegmentItem items[] = { { "|A|", Theme::accent() }, { "Re", Theme::accent() }, { "Im", Theme::accent() }, { "Sum", Theme::accent() } };
                     unsigned          mask    = ( p.temporal_show_abs ? 1u : 0u ) | ( p.temporal_show_re ? 2u : 0u ) |
                                        ( p.temporal_show_im ? 4u : 0u ) | ( p.temporal_show_superpos ? 8u : 0u );
                     const bool        changed = segmentedMulti( "##tpcurves", items, 4, mask );
                     if ( changed ) {
                         p.temporal_show_abs      = ( mask & 1u ) != 0;
                         p.temporal_show_re       = ( mask & 2u ) != 0;
                         p.temporal_show_im       = ( mask & 4u ) != 0;
                         p.temporal_show_superpos = ( mask & 8u ) != 0;
                     }
                     return changed;
                 } );
    (void)propertyRow( "Per component", { nullptr, RowState::Normal, "Draw each component's own curves. With several components they are always drawn; with one they repeat the sum." },
                       [&]( float ) { return switchControl( "##tpcomps", p.temporal_show_components ); } );
    const int n_steps_max = ( sys.p.dt > 0.0 ) ? std::max( 200, (int)( ( sys.t_max - sys.p.t ) / sys.p.dt ) ) : 2000;
    propertyRow( "Samples", { nullptr, RowState::Normal, "Sample points per curve." }, [&]( float w ) {
        const bool changed = intField( "##tmpsteps", p.temporal_n_steps, w, 10, n_steps_max );
        if ( changed ) p.temporal_n_steps = std::clamp( p.temporal_n_steps, 10, n_steps_max );
        return changed;
    } );
}

}

void EnvelopeEditorManager::previewTabSwitch( EnvelopeEditorPanel& p ) {
    const SegmentItem items[] = { { "Spatial", Theme::accent(), "Where the envelope is, as an image" },
                                  { "Temporal", Theme::accent(), "How the components vary in time" } };
    int               idx     = p.active_preview_tab == EnvelopeEditorPanel::PreviewTab::Spatial ? 0 : 1;
    if ( segmentedSingle( "##env_tab", items, 2, idx ) )
        p.active_preview_tab = idx == 0 ? EnvelopeEditorPanel::PreviewTab::Spatial : EnvelopeEditorPanel::PreviewTab::Temporal;
}

void EnvelopeEditorManager::previewSidebar( GuiContext& ctx, EnvelopeEditorPanel& p, bool spatial, bool temporal ) {
    const bool is_complex_target = ctx.envelopes.validIndex( p.selected_target ) ? ctx.envelopes[p.selected_target].is_complex : false;
    if ( spatial ) {
        if ( sectionBegin( "##env_view", Icon::kView, "Spatial view" ) ) spatialViewRows( ctx, p, is_complex_target );
        sectionEnd();
    }
    if ( temporal ) {
        if ( sectionBegin( "##env_axis", Icon::kTemporal, "Temporal view" ) ) temporalAxisRows( ctx.system(), p );
        sectionEnd();
    }
}

void EnvelopeEditorManager::renderPreviewColumn( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    if ( p.active_preview_tab == EnvelopeEditorPanel::PreviewTab::Spatial )
        renderSpatialCanvas( ctx, p, true );
    else
        renderTemporalPlot( ctx, p, true );
}

void EnvelopeEditorManager::renderView( GuiContext& ctx ) {
    if ( !view_open ) return;
    EnvelopeEditorPanel* target = ctx.envelopes.count() > 0 ? sourcesPanel( ctx ) : nullptr;

    EditorChrome chrome;
    chrome.data.push_back( [&] {
        ImGui::AlignTextToFramePadding();
        const std::string text = target ? ( target->reference_mode ? "Reference" : ctx.envelopes[target->selected_target].label ) : std::string( "no envelope" );
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
        ImGui::TextUnformatted( text.c_str() );
        ImGui::PopStyleColor();
    } );
    chrome.actions.push_back( { "envview_toprops", Icon::kSources, "", "Edit components: show the selected envelope in the Properties Sources tab.", false,
                                [&ctx] { ctx.windows.properties.show( RailTab::Sources ); } } );
    chrome.sidebar = [&] {
        CompactRows compact;
        if ( target ) previewSidebar( ctx, *target, true, true );
    };
    setEditorChrome( std::move( chrome ) );
    if ( const ImGuiID dock = ctx.dock.targetFor( view_dock_id, kEnvelopeViewWindowId ) )
        ImGui::SetNextWindowDockID( dock, ImGuiCond_Appearing );
    if ( !beginWindow( ctx, kEnvelopeViewWindowId, &view_open, 0, WindowSize::Large ) ) {
        endWindow();
        return;
    }
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() ) view_dock_id = dock_id;

    if ( !target ) {
        if ( emptyState( Icon::kEnvelopeView, "No envelope selected. Pick one in the Sources tab.", "Open Sources" ) )
            ctx.windows.properties.show( RailTab::Sources );
        endWindow();
        return;
    }

    syncPanel( ctx, *target );
    if ( !target->preview.valid() ) {
        target->preview.init( (int)ctx.system().p.N_c, (int)ctx.system().p.N_r );
        target->preview_dirty = true;
    }
    rebuildPreview( ctx, *target );

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float  gap   = ImGui::GetStyle().ItemSpacing.y;
    const float  top_h = std::max( 1.f, ( avail.y - gap ) * 0.6f );
    if ( ImGui::BeginChild( "##envview_spatial", ImVec2( 0.f, top_h ), ImGuiChildFlags_None ) )
        renderSpatialCanvas( ctx, *target, false );
    ImGui::EndChild();
    if ( ImGui::BeginChild( "##envview_temporal", ImVec2( 0.f, 0.f ), ImGuiChildFlags_None ) )
        renderTemporalPlot( ctx, *target, false );
    ImGui::EndChild();

    endWindow();
}

namespace {

/**
 * @brief Evaluates one temporal component at @p tk.
 * Uses the same analytic functions as Envelope::updateTemporal so the plot cannot
 * disagree with the solver; a constant component contributes a flat 1+0i.
 * @param[in] t [const TemporalComponentEdit&] Temporal component to evaluate.
 * @param[in] tk [float] Time at which to evaluate it.
 * @return [Type::complex] Complex component value at `tk`.
 */
Type::complex temporalValueAt( const TemporalComponentEdit& t, float tk ) {
    switch ( t.type_idx ) {
        case 1: return Type::complex{ (Type::real)gaussian_envelope( (Type::real)tk, (Type::real)t.t0, (Type::real)t.sigma, (Type::real)t.freq ), 0.0 };
        case 2: return gaussian_complex_oscillator( (Type::real)tk, (Type::real)t.t0, (Type::real)t.sigma, (Type::real)t.freq );
        case 3: return Type::complex{ (Type::real)gaussian_oscillator( (Type::real)tk, (Type::real)t.t0, (Type::real)t.sigma, (Type::real)t.freq ), 0.0 };
        default: return Type::complex{ 1.0, 0.0 };
    }
}

/**
 * @brief Sums a layer's temporal components at @p tk, which is its amplitude in the host evaluation.
 * @param[in] comp [const SpatialComponentEdit&] Spatial component whose temporal list is summed.
 * @param[in] tk [float] Time at which to evaluate.
 * @return [Type::complex] Sum of the component's temporal values at `tk`; zero when it has none.
 */
Type::complex componentTemporalValueAt( const SpatialComponentEdit& comp, float tk ) {
    Type::complex acc{ 0.0, 0.0 };
    for ( const auto& t : comp.temporals ) acc += temporalValueAt( t, tk );
    return acc;
}

}

void EnvelopeEditorManager::renderTemporalPlot( GuiContext& ctx, EnvelopeEditorPanel& p, bool interactive ) {
    auto& sys = ctx.system();

    std::vector<int> visible;
    for ( int ci = 0; ci < (int)p.components.size(); ci++ ) {
        const auto& comp = p.components[ci];
        if ( !comp.is_noise_layer && comp.enabled ) visible.push_back( ci );
    }

    float t_lo = p.temporal_t_lo, t_hi = p.temporal_t_hi;
    if ( p.temporal_auto_range ) {
        bool any = false;
        for ( int ci : visible ) {
            const auto& comp = p.components[ci];
            for ( const auto& t : comp.temporals ) {
                if ( t.type_idx == 0 ) continue;
                const float abs_s = std::abs( t.sigma ) < 1e-9f ? 1.f : std::abs( t.sigma );
                const float lo = t.t0 - 4.f * abs_s;
                const float hi = t.t0 + 4.f * abs_s;
                if ( !any ) { t_lo = lo; t_hi = hi; any = true; }
                else { t_lo = std::min( t_lo, lo ); t_hi = std::max( t_hi, hi ); }
            }
        }
        if ( !any ) { t_lo = 0.f; t_hi = 10.f; }
        if ( t_hi - t_lo < 1e-6f ) t_hi = t_lo + 1.f;
    }

    const float cur_t = (float)sys.p.t;
    const int N_plot = std::max( 2, p.temporal_n_steps );
    const ImVec2 avail_tp = ImGui::GetContentRegionAvail();
    const TimeScale ts = timeScaleFor( std::max( std::fabs( (double)t_lo ), std::fabs( (double)t_hi ) ) );
    const double    tf = ts.factor;
    const bool show_components = visible.size() > 1 || p.temporal_show_components || !p.temporal_show_superpos;

    if ( ImPlot::BeginPlot( "##tenv_main", avail_tp, ImPlotFlags_NoTitle ) ) {
        ImPlot::SetupAxes( axisLabel( "t", ts.unit ).c_str(), "amplitude" );
        ImPlot::SetupAxisLimits( ImAxis_X1, t_lo * tf, t_hi * tf, ImPlotCond_Always );
        ImPlot::SetupAxisLimits( ImAxis_Y1, -1.15, 1.15, ImPlotCond_Always );

        std::vector<float> xs( N_plot ), s_re( N_plot ), s_im( N_plot ), s_abs( N_plot );
        for ( int k = 0; k < N_plot; k++ ) {
            const float tk = t_lo + ( t_hi - t_lo ) * k / float( N_plot - 1 );
            xs[k] = (float)( (double)tk * tf );
            Type::complex acc{ 0.0, 0.0 };
            for ( int ci : visible ) acc += componentTemporalValueAt( p.components[ci], tk );
            s_re[k]  = (float)Math::real( acc );
            s_im[k]  = (float)Math::imag( acc );
            s_abs[k] = (float)Math::sqrt( Math::abs2( acc ) );
        }

        for ( int ci : visible ) {
            auto& comp = p.components[ci];
            const bool has_imag = std::any_of( comp.temporals.begin(), comp.temporals.end(),
                                               []( const TemporalComponentEdit& t ) { return t.type_idx == 2; } );
            std::vector<float> yre, yim, yabs;
            if ( show_components ) {
                yre.resize( N_plot );
                yim.resize( N_plot );
                yabs.resize( N_plot );
                for ( int k = 0; k < N_plot; k++ ) {
                    const float tk = t_lo + ( t_hi - t_lo ) * k / float( N_plot - 1 );
                    const Type::complex v = componentTemporalValueAt( comp, tk );
                    yre[k]  = (float)Math::real( v );
                    yim[k]  = (float)Math::imag( v );
                    yabs[k] = (float)Math::sqrt( Math::abs2( v ) );
                }
            }
            const ImVec4 col = Theme::seriesColor( ci );
            char lbl[40];

            if ( show_components && p.temporal_show_abs ) {
                snprintf( lbl, sizeof( lbl ), "[%d] |A|", ci );
                ImPlotSpec _s; _s.LineColor = Theme::withAlpha( Theme::shade( col, 0.7f ), 0.7f ); _s.LineWeight = 1.2f;
                ImPlot::PlotLine( lbl, xs.data(), yabs.data(), N_plot, _s );
            }
            if ( show_components && p.temporal_show_re ) {
                snprintf( lbl, sizeof( lbl ), "[%d] Re", ci );
                ImPlotSpec _s; _s.LineColor = col; _s.LineWeight = 1.5f;
                ImPlot::PlotLine( lbl, xs.data(), yre.data(), N_plot, _s );
            }
            if ( show_components && p.temporal_show_im && has_imag ) {
                snprintf( lbl, sizeof( lbl ), "[%d] Im", ci );
                ImPlotSpec _s; _s.LineColor = Theme::withAlpha( Theme::mix( col, Theme::success(), 0.45f ), 0.85f ); _s.LineWeight = 1.2f;
                ImPlot::PlotLine( lbl, xs.data(), yim.data(), N_plot, _s );
            }

            if ( interactive && ci == p.selected_component && !comp.locked && !comp.temporals.empty() ) {
                auto& t         = comp.temporals.front();
                double t0_d     = (double)t.t0 * tf;
                double sigma_lo = (double)( t.t0 - std::abs( t.sigma ) ) * tf;
                double sigma_hi = (double)( t.t0 + std::abs( t.sigma ) ) * tf;

                bool changed = ImPlot::DragLineX( ci * 3 + 0, &t0_d, col, 2.f );
                if ( changed ) {
                    const double shift = t0_d - (double)t.t0 * tf;
                    t.t0 = (float)( t0_d / tf );
                    sigma_lo += shift; sigma_hi += shift;
                    p.markEdited();
                }

                const ImVec4 sigma_col = Theme::withAlpha( col, 0.55f );
                bool sl = ImPlot::DragLineX( ci * 3 + 1, &sigma_lo, sigma_col, 1.5f );
                if ( sl ) {
                    t.sigma = (float)( (double)t.t0 - sigma_lo / tf );
                    if ( t.sigma < 0.001f ) t.sigma = 0.001f;
                    p.markEdited();
                }
                bool sr = ImPlot::DragLineX( ci * 3 + 2, &sigma_hi, sigma_col, 1.5f );
                if ( sr ) {
                    t.sigma = (float)( sigma_hi / tf - (double)t.t0 );
                    if ( t.sigma < 0.001f ) t.sigma = 0.001f;
                    p.markEdited();
                }
            }
        }

        if ( p.temporal_show_superpos ) {
            if ( p.temporal_show_abs ) {
                ImPlotSpec _s; _s.LineColor = Theme::text(); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "Σ |A|", xs.data(), s_abs.data(), N_plot, _s );
            }
            if ( p.temporal_show_re ) {
                ImPlotSpec _s; _s.LineColor = Theme::seriesColor( 3 ); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "Σ Re", xs.data(), s_re.data(), N_plot, _s );
            }
            if ( p.temporal_show_im ) {
                ImPlotSpec _s; _s.LineColor = Theme::seriesColor( 1 ); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "Σ Im", xs.data(), s_im.data(), N_plot, _s );
            }
        }

        double t_now_d = (double)cur_t * tf;
        { ImPlotSpec _s; _s.LineColor = Theme::withAlpha( Theme::danger(), 0.9f ); _s.LineWeight = 1.5f;
          ImPlot::PlotInfLines( "t_now", &t_now_d, 1, _s ); }

        ImPlot::EndPlot();
    }
}

void EnvelopeEditorManager::renderSpatialCanvas( GuiContext& ctx, EnvelopeEditorPanel& p, bool interactive ) {
    auto& sys = ctx.system();

    ImVec2 avail = ImGui::GetContentRegionAvail();
    const float full_w = std::max( 1.f, avail.x );
    const float full_h = std::max( 1.f, avail.y );

    const auto layout = computeLetterboxLayout( ImVec2( full_w, full_h ), (float)sys.p.L_x, (float)sys.p.L_y, true );
    const ImVec2 img_size = layout.img_size;

    const float uv_size = 1.0f / p.zoom_scale;
    const ImVec2 uv0( p.pan_u,            1.0f - p.pan_v            );
    const ImVec2 uv1( p.pan_u + uv_size,  1.0f - p.pan_v - uv_size );

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 pre_cursor = ImGui::GetCursorScreenPos();

    dl->AddRectFilled( pre_cursor, ImVec2( pre_cursor.x + full_w, pre_cursor.y + full_h ), ImGui::GetColorU32( ImGuiCol_WindowBg ) );

    ImVec2 img_cursor( pre_cursor.x + layout.cursor_offset.x, pre_cursor.y + layout.cursor_offset.y );
    ImVec2 img_p1( img_cursor.x + img_size.x, img_cursor.y + img_size.y );

    ImTextureID tex_id = 0;
    if ( p.preview.valid() ) {
        tex_id = p.preview.imguiTextureId();
        dl->AddImage( tex_id, img_cursor, img_p1, uv0, uv1 );
    } else {
        dl->AddRectFilled( img_cursor, img_p1, ImGui::GetColorU32( Theme::windowBg() ) );
    }

    ImGui::InvisibleButton( "##canvas", ImVec2( std::max( 1.f, full_w ), std::max( 1.f, full_h ) ) );
    const bool canvas_hovered = ImGui::IsItemHovered();
    const bool canvas_active  = ImGui::IsItemActive();

    const ImVec2 mp       = ImGui::GetIO().MousePos;
    const bool   in_image = mp.x >= img_cursor.x && mp.x <= img_p1.x
                         && mp.y >= img_cursor.y && mp.y <= img_p1.y;

    applyZoomPanInteraction( p.zoom_scale, p.pan_u, p.pan_v,
                             img_cursor, img_size,
                             canvas_hovered, canvas_active, in_image,
                             p.drag_mode == EnvelopeEditorPanel::DragMode::None );

    const float L_x = (float)sys.p.L_x, L_y = (float)sys.p.L_y;
    auto physToScreen = [&]( float phx, float phy ) -> ImVec2 {
        float u = (float)imageFrac( phx, (int)sys.p.N_c, L_x );
        float v = 1.0f - (float)imageFrac( phy, (int)sys.p.N_r, L_y );
        return { img_cursor.x + ( u - p.pan_u ) * p.zoom_scale * img_size.x,
                 img_cursor.y + ( v - p.pan_v ) * p.zoom_scale * img_size.y };
    };
    auto screenToPhys = [&]( ImVec2 sc ) -> std::pair<float, float> {
        float u = p.pan_u + ( sc.x - img_cursor.x ) / ( p.zoom_scale * img_size.x );
        float v = p.pan_v + ( sc.y - img_cursor.y ) / ( p.zoom_scale * img_size.y );
        return { (float)imageCoord( u, (int)sys.p.N_c, L_x ), (float)imageCoord( 1.0f - v, (int)sys.p.N_r, L_y ) };
    };

    {
        ImVec2 mouse = ImGui::GetIO().MousePos;

        if ( interactive && canvas_hovered && in_image && ImGui::IsMouseClicked( ImGuiMouseButton_Left )
             && p.drag_mode == EnvelopeEditorPanel::DragMode::None ) {
            const float hit_r = 10.f;
            auto dist = [&]( ImVec2 a, ImVec2 b ) {
                float dx = a.x - b.x, dy = a.y - b.y;
                return std::sqrt( dx * dx + dy * dy );
            };
            for ( int ci = (int)p.components.size() - 1; ci >= 0; ci-- ) {
                auto& comp = p.components[ci];
                if ( comp.locked ) continue;
                ImVec2 center = physToScreen( comp.x, comp.y );
                ImVec2 hx     = physToScreen( comp.x + comp.width_x, comp.y );
                ImVec2 hy     = physToScreen( comp.x, comp.y + comp.width_y );

                if ( dist( mouse, hx ) < hit_r ) {
                    p.drag_mode = EnvelopeEditorPanel::DragMode::ResizeX;
                    p.drag_component = ci; p.drag_start_mouse = mouse;
                    p.drag_start_wx = comp.width_x; p.selected_component = ci;
                    break;
                }
                if ( dist( mouse, hy ) < hit_r ) {
                    p.drag_mode = EnvelopeEditorPanel::DragMode::ResizeY;
                    p.drag_component = ci; p.drag_start_mouse = mouse;
                    p.drag_start_wy = comp.width_y; p.selected_component = ci;
                    break;
                }
                if ( dist( mouse, center ) < hit_r ) {
                    p.drag_mode = EnvelopeEditorPanel::DragMode::Move;
                    p.drag_component = ci; p.drag_start_mouse = mouse;
                    p.drag_start_x = comp.x; p.drag_start_y = comp.y;
                    p.selected_component = ci;
                    break;
                }
            }
        }

        if ( interactive && p.drag_mode != EnvelopeEditorPanel::DragMode::None
             && p.drag_component >= 0 && p.drag_component < (int)p.components.size() ) {
            if ( ImGui::IsMouseDown( ImGuiMouseButton_Left ) ) {
                auto& comp = p.components[p.drag_component];
                float dx_phys = ( mouse.x - p.drag_start_mouse.x ) / ( p.zoom_scale * img_size.x ) * L_x;
                float dy_phys = -( mouse.y - p.drag_start_mouse.y ) / ( p.zoom_scale * img_size.y ) * L_y;
                if ( p.drag_mode == EnvelopeEditorPanel::DragMode::Move ) {
                    comp.x = p.drag_start_x + dx_phys;
                    comp.y = p.drag_start_y + dy_phys;
                } else if ( p.drag_mode == EnvelopeEditorPanel::DragMode::ResizeX ) {
                    comp.width_x = std::max( 0.01f, p.drag_start_wx + dx_phys );
                } else if ( p.drag_mode == EnvelopeEditorPanel::DragMode::ResizeY ) {
                    comp.width_y = std::max( 0.01f, p.drag_start_wy + dy_phys );
                }
                p.markEdited();
            } else {
                p.drag_mode = EnvelopeEditorPanel::DragMode::None;
            }
        }

        if ( interactive && canvas_hovered && ImGui::IsMouseClicked( ImGuiMouseButton_Right )
             && p.drag_mode == EnvelopeEditorPanel::DragMode::None ) {
            auto [phx, phy] = screenToPhys( mouse );
            SpatialComponentEdit nc;
            nc.x = phx; nc.y = phy;
            nc.temporals.push_back( TemporalComponentEdit{} );
            p.components.push_back( nc );
            p.selected_component = (int)p.components.size() - 1;
            p.markEdited();
        }
    }

    if ( !ImGui::IsMouseDown( ImGuiMouseButton_Left ) )
        p.drag_mode = EnvelopeEditorPanel::DragMode::None;

    for ( int ci = 0; ci < (int)p.components.size(); ci++ ) {
        const auto& comp = p.components[ci];
        ImVec2 center = physToScreen( comp.x, comp.y );
        ImVec2 hx     = physToScreen( comp.x + comp.width_x, comp.y );
        ImVec2 hy     = physToScreen( comp.x, comp.y + comp.width_y );

        float r = std::min(
            std::abs( hx.x - center.x ),
            std::abs( hy.y - center.y )
        );
        r = std::max( 3.f, std::min( r, 80.f ) );

        const bool is_sel    = ( ci == p.selected_component );
        const bool is_locked = comp.locked;
        ImU32 col_circle = is_locked ? ImGui::GetColorU32( Theme::withAlpha( Theme::textDim(), 130.f / 255.f ) )
                         : ( is_sel ? ImGui::GetColorU32( Theme::withAlpha( Theme::warning(), 200.f / 255.f ) )
                                    : ImGui::GetColorU32( Theme::withAlpha( Theme::accent(),  140.f / 255.f ) ) );
        ImU32 col_handle = is_locked ? ImGui::GetColorU32( Theme::withAlpha( Theme::textDim(), 130.f / 255.f ) )
                         : ( is_sel ? ImGui::GetColorU32( Theme::withAlpha( Theme::danger(),  220.f / 255.f ) )
                                    : ImGui::GetColorU32( Theme::withAlpha( Theme::success(), 180.f / 255.f ) ) );

        dl->AddCircle( center, r, col_circle, 32, 1.5f );
        if ( !interactive ) continue;
        dl->AddLine( center, hx, col_circle, 1.0f );
        dl->AddLine( center, hy, col_circle, 1.0f );
        dl->AddCircleFilled( hx, 5.f, col_handle );
        dl->AddCircleFilled( hy, 5.f, col_handle );
        dl->AddCircleFilled( center, 4.f, col_circle );
    }

    if ( p.zoom_scale > 1.01f && tex_id )
        drawMinimap( dl, tex_id, img_cursor, img_p1, img_size,
                     p.zoom_scale, p.pan_u, p.pan_v );
}

}

#endif
