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
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/zoom_pan.hpp"

namespace PHOENIX::Gui {

void EnvelopeEditorManager::renderPreviewColumn( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    ImGui::BeginChild( "##enved_right", ImVec2( 0, 0 ), false );

    auto& sys = ctx.system();
    const bool is_complex_target = ctx.envelopes.validIndex( p.selected_target )
                                   ? ctx.envelopes[p.selected_target].is_complex : false;

    {
        const SegmentItem tab_items[] = { { "Spatial", Theme::accent() }, { "Temporal", Theme::accent() } };
        int tab_int = (int)p.active_preview_tab;
        if ( segmentedSingle( "##envtab", tab_items, 2, tab_int ) )
            p.active_preview_tab = (EnvelopeEditorPanel::PreviewTab)tab_int;
    }
    ImGui::SameLine();

    if ( p.active_preview_tab == EnvelopeEditorPanel::PreviewTab::Spatial ) {
        if ( is_complex_target ) {
            ImGui::SetNextItemWidth( 90.f );
            int mode_int = (int)p.preview_mode;
            if ( displayModeCombo( "##previewmode", mode_int ) ) {
                p.preview_mode  = (DisplayMode)mode_int;
                p.preview_dirty = true;
            }
            ImGui::SameLine();
        }
        {
            ImGui::SetNextItemWidth( 90.f );
            if ( ctx.colormaps.combo( "##envpcmap", p.colormap_idx ) )
                p.preview_dirty = true;
            ImGui::SameLine();
        }
        {
            if ( toggleChip( "Log##envplog", p.log_scale, Theme::accent() ) ) p.preview_dirty = true;
            ImGui::SameLine();
            if ( toggleChip( "Fix range##envpfr", p.use_manual_range, Theme::accent() ) ) p.preview_dirty = true;
            ImGui::SameLine();
            (void)toggleChip( "Square##envsq", p.square_aspect, Theme::accent() );
            attachTooltip( "Force square pixels (letterbox to N_c:N_r aspect ratio)" );
            ImGui::SameLine();
            if ( toggleChip( "Time##envptime", p.preview_time_mode, Theme::accent() ) ) p.preview_dirty = true;
            attachTooltip( "Preview the superposition the simulation sees: each temporal group is weighted by\n"
                           "its temporal envelope at a chosen time. Off = static sum of the raw spatial parts\n"
                           "(all groups weight 1)." );
            ImGui::SameLine();
            if ( ghostButton( ICON_ROTATE_LEFT "  Reset view##envrv" ) ) { p.zoom_scale = 1.f; p.pan_u = p.pan_v = 0.f; }
            attachTooltip( "Reset zoom and pan to default (double-click preview also works)" );
            if ( p.use_manual_range ) {
                ImGui::SameLine();
                if ( inlineDouble( "min", "##envpmin", &p.manual_min, 70.f, "%.2e" ) ) p.preview_dirty = true;
                ImGui::SameLine();
                if ( inlineDouble( "max", "##envpmax", &p.manual_max, 70.f, "%.2e" ) ) p.preview_dirty = true;
            }
            // Preview time over [0, t_max]: drives the temporal weighting (when
            // `Time` is on) AND any spatial movement.
            {
                const float tmax = (float)( sys.t_max > 0.0 ? sys.t_max : 1.0 );
                if ( p.preview_follow_sim ) p.preview_time = (float)sys.p.t;
                p.preview_time = std::clamp( p.preview_time, 0.f, tmax );
                ImGui::SetNextItemWidth( 180.f );
                if ( ImGui::SliderFloat( "##envpt", &p.preview_time, 0.f, tmax,
                                         p.preview_follow_sim ? "t=%.4g (sim)" : "t=%.4g ps" ) ) {
                    p.preview_follow_sim = false;
                    p.preview_dirty      = true;
                }
                attachTooltip( "Preview time from 0 to t_max. With a movement this is the\n"
                               "envelope's position at that time." );
                ImGui::SameLine();
                if ( toggleChip( "Follow t##envptfollow", p.preview_follow_sim, Theme::accent() ) )
                    p.preview_dirty = true;
                attachTooltip( "Track the live simulation time." );
            }
        }

        renderSpatialCanvas( ctx, p );
    } else {
        (void)labeledSwitch( "Auto", p.temporal_auto_range, "##tpauto" );
        attachTooltip( "Auto-fit time axis to component extents" );
        if ( !p.temporal_auto_range ) {
            ImGui::SameLine();
            (void)inlineFloat( "t_lo", "##tplo", &p.temporal_t_lo, 60.f, "%.2f" );
            ImGui::SameLine();
            (void)inlineFloat( "t_hi", "##tphi", &p.temporal_t_hi, 60.f, "%.2f" );
        }
        ImGui::SameLine();
        (void)toggleChip( "|A|##tpabs", p.temporal_show_abs, Theme::accent() ); ImGui::SameLine();
        (void)toggleChip( "Re##tpre",   p.temporal_show_re,  Theme::accent() ); ImGui::SameLine();
        (void)toggleChip( "Im##tpim",   p.temporal_show_im,  Theme::accent() );
        ImGui::SameLine();
        (void)toggleChip( "Σ##tpsum",   p.temporal_show_superpos, Theme::accent() );
        attachTooltip( "Overlay the superposition: complex sum of all components' temporal envelopes" );
        ImGui::SameLine();
        {
            const int n_steps_max = ( sys.p.dt > 0.0 )
                ? std::max( 200, (int)( ( sys.t_max - sys.p.t ) / sys.p.dt ) )
                : 2000;
            ImGui::SetNextItemWidth( 150.f );
            if ( ImGui::SliderInt( "Steps##tmpsteps", &p.temporal_n_steps, 10, n_steps_max ) )
                p.temporal_n_steps = std::clamp( p.temporal_n_steps, 10, n_steps_max );
        }

        renderTemporalPlot( ctx, p );
    }

    ImGui::EndChild(); // right column
}

namespace {

// Complex temporal envelope value of a component at time tk. A constant
// temporal component is a flat line at 1+0i; the other types evaluate their
// analytic form directly (the same functions Envelope::updateTemporal uses).
Type::complex temporalValueAt( const TemporalComponentEdit& t, float tk ) {
    switch ( t.type_idx ) {
        case 1: return Type::complex{ (Type::real)gaussian_envelope( (Type::real)tk, (Type::real)t.t0, (Type::real)t.sigma, (Type::real)t.freq ), 0.0 };
        case 2: return gaussian_complex_oscillator( (Type::real)tk, (Type::real)t.t0, (Type::real)t.sigma, (Type::real)t.freq );
        case 3: return Type::complex{ (Type::real)gaussian_oscillator( (Type::real)tk, (Type::real)t.t0, (Type::real)t.sigma, (Type::real)t.freq ), 0.0 };
        default: return Type::complex{ 1.0, 0.0 }; // constant
    }
}

// A layer's amplitude is the host sum of its temporal components.
Type::complex componentTemporalValueAt( const SpatialComponentEdit& comp, float tk ) {
    Type::complex acc{ 0.0, 0.0 };
    for ( const auto& t : comp.temporals ) acc += temporalValueAt( t, tk );
    return acc;
}

} // namespace

void EnvelopeEditorManager::renderTemporalPlot( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    auto& sys = ctx.system();

    // Every enabled non-noise layer participates, constant-temporal ones too
    // (they plot as a flat line at 1.0 instead of being silently dropped).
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
                if ( t.type_idx == 0 ) continue; // constant has no extent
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

    static const ImVec4 comp_colors[] = {
        { 0.3f, 0.8f, 1.0f, 1.f }, { 1.0f, 0.6f, 0.1f, 1.f },
        { 0.4f, 1.0f, 0.4f, 1.f }, { 1.0f, 0.3f, 0.5f, 1.f },
        { 0.8f, 0.5f, 1.0f, 1.f }, { 1.0f, 1.0f, 0.3f, 1.f },
    };
    constexpr int n_colors = (int)( sizeof( comp_colors ) / sizeof( comp_colors[0] ) );

    if ( ImPlot::BeginPlot( "##tenv_main", avail_tp, ImPlotFlags_NoTitle ) ) {
        ImPlot::SetupAxes( "t (ps)", "amplitude" );
        ImPlot::SetupAxisLimits( ImAxis_X1, t_lo, t_hi, ImPlotCond_Always );
        ImPlot::SetupAxisLimits( ImAxis_Y1, -1.15, 1.15, ImPlotCond_Always );

        // Superposition: complex sum of every visible component's temporal
        // envelope, matching what the simulation stacks group by group.
        std::vector<float> xs( N_plot ), s_re( N_plot ), s_im( N_plot ), s_abs( N_plot );
        for ( int k = 0; k < N_plot; k++ ) {
            const float tk = t_lo + ( t_hi - t_lo ) * k / float( N_plot - 1 );
            xs[k] = tk;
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
            std::vector<float> yre( N_plot ), yim( N_plot ), yabs( N_plot );
            for ( int k = 0; k < N_plot; k++ ) {
                const float tk = t_lo + ( t_hi - t_lo ) * k / float( N_plot - 1 );
                const Type::complex v = componentTemporalValueAt( comp, tk );
                yre[k]  = (float)Math::real( v );
                yim[k]  = (float)Math::imag( v );
                yabs[k] = (float)Math::sqrt( Math::abs2( v ) );
            }
            const ImVec4& col = comp_colors[ci % n_colors];
            char lbl[40];

            if ( p.temporal_show_abs ) {
                snprintf( lbl, sizeof( lbl ), "[%d] |A|", ci );
                ImPlotSpec _s; _s.LineColor = ImVec4( col.x * 0.7f, col.y * 0.7f, col.z * 0.7f, 0.7f ); _s.LineWeight = 1.2f;
                ImPlot::PlotLine( lbl, xs.data(), yabs.data(), N_plot, _s );
            }
            if ( p.temporal_show_re ) {
                snprintf( lbl, sizeof( lbl ), "[%d] Re", ci );
                ImPlotSpec _s; _s.LineColor = col; _s.LineWeight = 1.5f;
                ImPlot::PlotLine( lbl, xs.data(), yre.data(), N_plot, _s );
            }
            if ( p.temporal_show_im && has_imag ) {
                snprintf( lbl, sizeof( lbl ), "[%d] Im", ci );
                ImPlotSpec _s; _s.LineColor = ImVec4( col.x * 0.6f, col.y + 0.3f * ( 1.f - col.y ), col.z * 0.6f, 0.85f ); _s.LineWeight = 1.2f;
                ImPlot::PlotLine( lbl, xs.data(), yim.data(), N_plot, _s );
            }

            // Only draw drag handles when this component is selected. They edit
            // the layer's first temporal component (the primary one).
            if ( ci == p.selected_component && !comp.locked && !comp.temporals.empty() ) {
                auto& t         = comp.temporals.front();
                double t0_d     = (double)t.t0;
                double sigma_lo = (double)( t.t0 - std::abs( t.sigma ) );
                double sigma_hi = (double)( t.t0 + std::abs( t.sigma ) );

                bool changed = ImPlot::DragLineX( ci * 3 + 0, &t0_d, col, 2.f );
                if ( changed ) {
                    const double shift = t0_d - (double)t.t0;
                    t.t0 = (float)t0_d;
                    // Keep sigma_lo/hi relative to t0
                    sigma_lo += shift; sigma_hi += shift;
                    p.preview_dirty = true;
                }

                ImVec4 sigma_col( col.x, col.y, col.z, 0.55f );
                bool sl = ImPlot::DragLineX( ci * 3 + 1, &sigma_lo, sigma_col, 1.5f );
                if ( sl ) {
                    t.sigma = (float)( (double)t.t0 - sigma_lo );
                    if ( t.sigma < 0.001f ) t.sigma = 0.001f;
                    p.preview_dirty = true;
                }
                bool sr = ImPlot::DragLineX( ci * 3 + 2, &sigma_hi, sigma_col, 1.5f );
                if ( sr ) {
                    t.sigma = (float)( sigma_hi - (double)t.t0 );
                    if ( t.sigma < 0.001f ) t.sigma = 0.001f;
                    p.preview_dirty = true;
                }
            }
        }

        // Superposition overlay (drawn last so it reads on top of the components)
        if ( p.temporal_show_superpos ) {
            if ( p.temporal_show_abs ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 1.f ); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "Σ |A|", xs.data(), s_abs.data(), N_plot, _s );
            }
            if ( p.temporal_show_re ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.9f, 0.2f, 0.9f, 1.f ); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "Σ Re", xs.data(), s_re.data(), N_plot, _s );
            }
            if ( p.temporal_show_im ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.9f, 0.6f, 0.2f, 1.f ); _s.LineWeight = 2.f;
                ImPlot::PlotLine( "Σ Im", xs.data(), s_im.data(), N_plot, _s );
            }
        }

        // Current simulation time indicator (red, non-draggable)
        double t_now_d = (double)cur_t;
        { ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 0.2f, 0.2f, 0.9f ); _s.LineWeight = 1.5f;
          ImPlot::PlotInfLines( "t_now", &t_now_d, 1, _s ); }

        ImPlot::EndPlot();
    }
}

void EnvelopeEditorManager::renderSpatialCanvas( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    auto& sys = ctx.system();

    ImVec2 avail = ImGui::GetContentRegionAvail();
    const float full_w = std::max( 1.f, avail.x );
    const float full_h = std::max( 1.f, avail.y );

    const auto layout = computeLetterboxLayout( ImVec2( full_w, full_h ),
                                                p.preview.width, p.preview.height,
                                                p.square_aspect );
    const ImVec2 img_size = layout.img_size;

    const float uv_size = 1.0f / p.zoom_scale;
    // SFML Y-flip: pan_v=0 → top of image → SFML GL v=1; same as MatrixPanel
    const ImVec2 uv0( p.pan_u,            1.0f - p.pan_v            );
    const ImVec2 uv1( p.pan_u + uv_size,  1.0f - p.pan_v - uv_size );

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 pre_cursor = ImGui::GetCursorScreenPos();

    if ( p.square_aspect )
        dl->AddRectFilled( pre_cursor,
                           ImVec2( pre_cursor.x + full_w, pre_cursor.y + full_h ),
                           ImGui::GetColorU32( ImGuiCol_WindowBg ) );

    ImVec2 img_cursor( pre_cursor.x + layout.cursor_offset.x, pre_cursor.y + layout.cursor_offset.y );
    ImVec2 img_p1( img_cursor.x + img_size.x, img_cursor.y + img_size.y );

    ImTextureID tex_id = 0;
    if ( p.preview.valid() ) {
        tex_id = p.preview.imguiTextureId();
        dl->AddImage( tex_id, img_cursor, img_p1, uv0, uv1 );
    } else {
        dl->AddRectFilled( img_cursor, img_p1, ImGui::GetColorU32( Theme::windowBg() ) );
    }

    // InvisibleButton covers full layout space; interaction restricted to image bounds
    ImGui::InvisibleButton( "##canvas", ImVec2( full_w, full_h ) );
    const bool canvas_hovered = ImGui::IsItemHovered();
    const bool canvas_active  = ImGui::IsItemActive();

    const ImVec2 mp       = ImGui::GetIO().MousePos;
    const bool   in_image = mp.x >= img_cursor.x && mp.x <= img_p1.x
                         && mp.y >= img_cursor.y && mp.y <= img_p1.y;

    // Suppress panning while a component drag is active so the two interactions are exclusive.
    applyZoomPanInteraction( p.zoom_scale, p.pan_u, p.pan_v,
                             img_cursor, img_size,
                             canvas_hovered, canvas_active, in_image,
                             /*allow_pan=*/ p.drag_mode == EnvelopeEditorPanel::DragMode::None );

    // Coordinate helpers. V counts from the top of the drawn image; the quad is
    // V-flipped so physical +y points up (data row 0 = -L/2 at the bottom).
    const float L_x = (float)sys.p.L_x, L_y = (float)sys.p.L_y;
    auto physToScreen = [&]( float phx, float phy ) -> ImVec2 {
        float u = ( phx + L_x * 0.5f ) / L_x;
        float v = 1.0f - ( phy + L_y * 0.5f ) / L_y;
        return { img_cursor.x + ( u - p.pan_u ) * p.zoom_scale * img_size.x,
                 img_cursor.y + ( v - p.pan_v ) * p.zoom_scale * img_size.y };
    };
    auto screenToPhys = [&]( ImVec2 sc ) -> std::pair<float, float> {
        float u = p.pan_u + ( sc.x - img_cursor.x ) / ( p.zoom_scale * img_size.x );
        float v = p.pan_v + ( sc.y - img_cursor.y ) / ( p.zoom_scale * img_size.y );
        return { u * L_x - L_x * 0.5f, ( 1.0f - v ) * L_y - L_y * 0.5f };
    };

    {
        ImVec2 mouse = ImGui::GetIO().MousePos;

        // Drag start - only when clicking inside the image (not the letterbox)
        if ( canvas_hovered && in_image && ImGui::IsMouseClicked( ImGuiMouseButton_Left )
             && p.drag_mode == EnvelopeEditorPanel::DragMode::None ) {
            const float hit_r = 10.f;
            auto dist = [&]( ImVec2 a, ImVec2 b ) {
                float dx = a.x - b.x, dy = a.y - b.y;
                return std::sqrt( dx * dx + dy * dy );
            };
            for ( int ci = (int)p.components.size() - 1; ci >= 0; ci-- ) {
                auto& comp = p.components[ci];
                if ( comp.locked ) continue; // locked components cannot be dragged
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

        // During drag - Y-flip: moving screen-down = physical-y decrease
        if ( p.drag_mode != EnvelopeEditorPanel::DragMode::None
             && p.drag_component >= 0 && p.drag_component < (int)p.components.size() ) {
            if ( ImGui::IsMouseDown( ImGuiMouseButton_Left ) ) {
                auto& comp = p.components[p.drag_component];
                // dx_phys: right=+; dy_phys: up=+ (the image is y-up, so screen down = -y)
                float dx_phys = ( mouse.x - p.drag_start_mouse.x ) / ( p.zoom_scale * img_size.x ) * L_x;
                float dy_phys = -( mouse.y - p.drag_start_mouse.y ) / ( p.zoom_scale * img_size.y ) * L_y;
                if ( p.drag_mode == EnvelopeEditorPanel::DragMode::Move ) {
                    comp.x = p.drag_start_x + dx_phys;
                    comp.y = p.drag_start_y + dy_phys;
                } else if ( p.drag_mode == EnvelopeEditorPanel::DragMode::ResizeX ) {
                    comp.width_x = std::max( 0.01f, p.drag_start_wx + dx_phys );
                } else if ( p.drag_mode == EnvelopeEditorPanel::DragMode::ResizeY ) {
                    // Handle is at (x, y+wy); moving it up = increasing wy
                    comp.width_y = std::max( 0.01f, p.drag_start_wy + dy_phys );
                }
                p.preview_dirty = true;
            } else {
                p.drag_mode = EnvelopeEditorPanel::DragMode::None;
            }
        }

        if ( canvas_hovered && ImGui::IsMouseClicked( ImGuiMouseButton_Right )
             && p.drag_mode == EnvelopeEditorPanel::DragMode::None ) {
            auto [phx, phy] = screenToPhys( mouse );
            SpatialComponentEdit nc;
            nc.x = phx; nc.y = phy;
            nc.temporals.push_back( TemporalComponentEdit{} );
            p.components.push_back( nc );
            p.selected_component = (int)p.components.size() - 1;
            p.preview_dirty = true;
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
        // Locked: grey out handles to signal they can't be dragged
        ImU32 col_circle = is_locked ? ImGui::GetColorU32( Theme::withAlpha( Theme::textDim(), 130.f / 255.f ) )
                         : ( is_sel ? ImGui::GetColorU32( Theme::withAlpha( Theme::warning(), 200.f / 255.f ) )
                                    : ImGui::GetColorU32( Theme::withAlpha( Theme::accent(),  140.f / 255.f ) ) );
        ImU32 col_handle = is_locked ? ImGui::GetColorU32( Theme::withAlpha( Theme::textDim(), 130.f / 255.f ) )
                         : ( is_sel ? ImGui::GetColorU32( Theme::withAlpha( Theme::danger(),  220.f / 255.f ) )
                                    : ImGui::GetColorU32( Theme::withAlpha( Theme::success(), 180.f / 255.f ) ) );

        dl->AddCircle( center, r, col_circle, 32, 1.5f );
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
