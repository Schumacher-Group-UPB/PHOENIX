#ifdef SFML_RENDER

#include "gui/windows/snapshot_compare_window.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>
#include "imgui.h"
#include "imspinner.h"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/zoom_pan.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/windows/snapshot_manager.hpp"

namespace PHOENIX::Gui {

namespace {

// One snapshot's field vector by its declared state-component name (nullptr
// when absent).
const Type::host_vector<Type::complex>* snapshotField( const SnapshotManager::Snapshot& s,
                                                       const std::string& field ) {
    return s.state( field );
}

} // namespace

std::vector<SnapshotCompareWindow::FieldEntry> SnapshotCompareWindow::buildFieldEntries() const {
    std::vector<FieldEntry> out;
    const System::SystemDocument& doc = System::activeDocument();
    for ( int mi : doc.stateMatrices() ) {
        const System::MatrixDecl& d = doc.matrices[(std::size_t)mi];
        out.push_back( { d.name, d.label.empty() ? d.name : d.label } );
    }
    return out;
}

void SnapshotCompareWindow::openCompareSnapshot( GuiContext& ctx, int snapshot_index ) {
    side_a_ = { SourceType::Snapshot, snapshot_index };
    // Default the right side to the live state when a solver exists; otherwise
    // leave it empty so the user picks intentionally.
    side_b_    = ctx.hasSolver() ? Side{ SourceType::Live, -1 } : Side{ SourceType::None, -1 };
    field_.clear(); // empty => first declared state component
    dirty_     = true;
    open       = true;
}

bool SnapshotCompareWindow::resolveSide( GuiContext& ctx, const Side& s, const std::string& field,
                                         Type::host_vector<Type::complex>& out,
                                         std::size_t& N_c, std::size_t& N_r, std::string& label ) {
    out.clear();
    N_c = N_r = 0;
    label.clear();

    if ( s.type == SourceType::Snapshot ) {
        auto& list = ctx.snapshots.snapshots;
        if ( s.index < 0 || s.index >= (int)list.size() ) return false;
        const auto& snap = list[s.index];
        const auto* v    = snapshotField( snap, field );
        if ( !v || v->empty() ) return false;
        out   = *v;
        N_c   = snap.N_c ? snap.N_c : ctx.system().p.N_c;
        N_r   = snap.N_r ? snap.N_r : ctx.system().p.N_r;
        label = "snapshot \"" + snap.label + "\"";
        return true;
    }

    if ( s.type == SourceType::Project ) {
        auto& list = ctx.setup.imported.snapshots;
        if ( s.index < 0 || s.index >= (int)list.size() ) return false;
        const auto  snap = fromPhoenixSnapshot( list[s.index] );
        const auto* v    = snapshotField( snap, field );
        if ( !v || v->empty() ) return false;
        out   = *v;
        N_c   = snap.N_c ? snap.N_c : ctx.system().p.N_c;
        N_r   = snap.N_r ? snap.N_r : ctx.system().p.N_r;
        label = "project \"" + snap.label + "\"";
        return true;
    }

    if ( s.type == SourceType::Live ) {
        // Probe the live solver under a pause so the download is one consistent
        // state, never a torn mid-iteration copy. The ScopedSolverPause resumes
        // the solver when it drove the pause itself.
        Solver* solver = ctx.solverOrNull();
        if ( !solver ) return false;
        const SnapshotManager::Snapshot snap = [&]() {
            ScopedSolverPause pause( ctx.solver_ctl );
            return ctx.snapshots.captureLive( *solver );
        }();
        const auto* v = snapshotField( snap, field );
        if ( !v || v->empty() ) return false;
        out   = *v;
        N_c   = ctx.system().p.N_c;
        N_r   = ctx.system().p.N_r;
        label = "live state";
        return true;
    }

    return false;
}

Type::host_vector<Type::complex> SnapshotCompareWindow::makeDisplayField(
    const Type::host_vector<Type::complex>& full, std::size_t N_c, std::size_t N_r,
    int& ds_c, int& ds_r ) const {
    ds_c = (int)N_c;
    ds_r = (int)N_r;
    const std::size_t mx = std::max( N_c, N_r );
    if ( mx > kMaxDim_ ) {
        ds_c = (int)( N_c * kMaxDim_ / mx );
        ds_r = (int)( N_r * kMaxDim_ / mx );
        if ( ds_c < 1 ) ds_c = 1;
        if ( ds_r < 1 ) ds_r = 1;
    }
    Type::host_vector<Type::complex> out( (std::size_t)ds_c * ds_r );
    for ( int rd = 0; rd < ds_r; ++rd ) {
        const std::size_t sr = std::min<std::size_t>( (std::size_t)rd * N_r / ds_r, N_r - 1 );
        for ( int cd = 0; cd < ds_c; ++cd ) {
            const std::size_t sc = std::min<std::size_t>( (std::size_t)cd * N_c / ds_c, N_c - 1 );
            out[(std::size_t)rd * ds_c + cd] = full[sr * N_c + sc];
        }
    }
    return out;
}

DisplayMode SnapshotCompareWindow::deltaDisplayMode() const {
    switch ( (Analysis::DeltaKind)delta_kind_ ) {
        case Analysis::DeltaKind::Complex:
            return delta_display_ == 1 ? DisplayMode::Abs2
                 : delta_display_ == 2 ? DisplayMode::Real
                                       : DisplayMode::Abs;
        case Analysis::DeltaKind::AbsDelta:
        case Analysis::DeltaKind::Abs2Delta:
            return DisplayMode::Real;
        case Analysis::DeltaKind::PhaseDelta:
            return DisplayMode::Phase;
    }
    return DisplayMode::Abs;
}

void SnapshotCompareWindow::rebuild( GuiContext& ctx ) {
    a_data_.clear(); b_data_.clear();
    a_disp_.clear(); b_disp_.clear(); delta_disp_.clear();
    a_label_.clear(); b_label_.clear();
    a_N_ = a_Nr_ = b_N_ = b_Nr_ = 0;
    a_dw_ = a_dh_ = b_dw_ = b_dh_ = delta_dw_ = delta_dh_ = 0;
    a_raw_min_ = a_raw_max_ = b_raw_min_ = b_raw_max_ = delta_raw_min_ = delta_raw_max_ = 0.0;
    has_a_ = has_b_ = has_delta_ = false;
    metrics_valid_ = false;

    has_a_ = resolveSide( ctx, side_a_, field_, a_data_, a_N_, a_Nr_, a_label_ );
    has_b_ = resolveSide( ctx, side_b_, field_, b_data_, b_N_, b_Nr_, b_label_ );

    const DisplayMode mode = (DisplayMode)display_mode_;
    auto makeBlit = [&]( PixelImage& img, const Type::host_vector<Type::complex>& disp,
                         DisplayMode m, double& rmin, double& rmax ) {
        if ( disp.empty() ) return;
        BlitOptions opt;
        opt.display_mode     = m;
        opt.log_scale        = log_scale_;
        opt.fft_shift        = fft_shift_;
        opt.use_manual_range = false;
        auto& cp             = ctx.colormaps.resolve( colormap_idx_, isPhase( m ) );
        const auto r         = pixelBlit<Type::complex>( img, disp.data(), disp.size(), opt, cp );
        if ( r.valid ) { rmin = r.raw_min; rmax = r.raw_max; }
    };

    if ( has_a_ && a_N_ > 0 && a_Nr_ > 0 ) {
        a_disp_ = makeDisplayField( a_data_, a_N_, a_Nr_, a_dw_, a_dh_ );
        img_a_.init( a_dw_, a_dh_ );
        makeBlit( img_a_, a_disp_, mode, a_raw_min_, a_raw_max_ );
    }
    if ( has_b_ && b_N_ > 0 && b_Nr_ > 0 ) {
        b_disp_ = makeDisplayField( b_data_, b_N_, b_Nr_, b_dw_, b_dh_ );
        img_b_.init( b_dw_, b_dh_ );
        makeBlit( img_b_, b_disp_, mode, b_raw_min_, b_raw_max_ );
    }

    // Difference + metrics need equal grids. The difference IMAGE is built from
    // the downsampled display fields (same downsample for A and B, so indices
    // align); the METRICS always use the FULL fields.
    if ( has_a_ && has_b_ && a_N_ == b_N_ && a_Nr_ == b_Nr_ && a_N_ > 0 ) {
        if ( normalize_ ) {
            // Relative difference: scale the delta by the larger amplitude so it
            // reads as a relative change (the colorbar still labels absolute
            // scaled values).
            double max_pow = 0.0;
            for ( size_t i = 0; i < a_disp_.size(); ++i )
                max_pow = std::max( max_pow, std::max( Math::abs2( a_disp_[i] ), Math::abs2( b_disp_[i] ) ) );
            if ( max_pow > 0.0 ) {
                const double s = std::sqrt( max_pow ); // amplitude, not amplitude²
                Type::host_vector<Type::complex> an, bn;
                an.reserve( a_disp_.size() );
                bn.reserve( b_disp_.size() );
                for ( size_t i = 0; i < a_disp_.size(); ++i ) {
                    an.push_back( a_disp_[i] / s );
                    bn.push_back( b_disp_[i] / s );
                }
                Analysis::buildDeltaField( (Analysis::DeltaKind)delta_kind_, an, bn, delta_disp_ );
            }
        } else {
            Analysis::buildDeltaField( (Analysis::DeltaKind)delta_kind_, a_disp_, b_disp_, delta_disp_ );
        }
        has_delta_ = !delta_disp_.empty();
        if ( has_delta_ ) {
            delta_dw_ = a_dw_; delta_dh_ = a_dh_; // same downsample as the A/B fields
            img_delta_.init( delta_dw_, delta_dh_ );
            makeBlit( img_delta_, delta_disp_, deltaDisplayMode(), delta_raw_min_, delta_raw_max_ );
        }

        auto&     sys = ctx.system();
        const double dx = sys.p.L_x / (double)a_N_;
        const double dy = sys.p.L_y / (double)a_Nr_;
        // The energy approximation is a GP functional: only offer it when the
        // active system declares the parameters it needs. An arbitrary system
        // gets the difference/overlap metrics but no energy row.
        const System::SystemDocument& doc = System::activeDocument();
        const bool has_energy = doc.findParameter( "h_bar_s" ) >= 0
                             && doc.findParameter( "m_eff" )   >= 0
                             && doc.findParameter( "g_c" )     >= 0;
        // The energy functional works in the solver's scaled units: h_bar_s,
        // m_eff and g_c are the declared system values the kernels integrate
        // with (deliberately not the SI built-in `h_bar`, which the old code
        // passed alongside the scaled mass).
        const auto sysReal = [&]( const char* name ) {
            const ParamValue v = sys.systemValue( name );
            const auto* r = std::get_if<Type::real>( &v );
            return r ? (double)*r : 0.0;
        };
        metrics_ = Analysis::compareFields( a_data_, b_data_, a_N_, a_Nr_,
                                            has_energy ? dx : 0.0, has_energy ? dy : 0.0,
                                            sysReal( "h_bar_s" ), sysReal( "m_eff" ), sysReal( "g_c" ) );
        metrics_valid_ = metrics_.valid;
    }
}

bool SnapshotCompareWindow::renderSourceCombo( GuiContext& ctx, const char* id, Side& side ) {
    // Build the flat item list with stable string storage for the combo scope.
    std::vector<std::string> names;
    std::vector<SourceType>  types;
    std::vector<int>         idxs;

    names.push_back( "— none —" );
    types.push_back( SourceType::None );
    idxs.push_back( -1 );

    if ( ctx.hasSolver() ) {
        names.push_back( "Live state" );
        types.push_back( SourceType::Live );
        idxs.push_back( -1 );
    }
    for ( int i = 0; i < (int)ctx.snapshots.snapshots.size(); ++i ) {
        names.push_back( "Snapshot: " + ctx.snapshots.snapshots[i].label );
        types.push_back( SourceType::Snapshot );
        idxs.push_back( i );
    }
    for ( int i = 0; i < (int)ctx.setup.imported.snapshots.size(); ++i ) {
        names.push_back( "Project: " + ctx.setup.imported.snapshots[i].label );
        types.push_back( SourceType::Project );
        idxs.push_back( i );
    }

    int cur = 0;
    for ( size_t i = 0; i < types.size(); ++i )
        if ( types[i] == side.type && idxs[i] == side.index ) { cur = (int)i; break; }

    bool changed = false;
    ImGui::SetNextItemWidth( 220.f );
    if ( ImGui::BeginCombo( id, names[cur].c_str() ) ) {
        for ( int i = 0; i < (int)names.size(); ++i ) {
            const bool sel = ( i == cur );
            if ( ImGui::Selectable( names[i].c_str(), sel ) ) {
                if ( side.type != types[i] || side.index != idxs[i] ) {
                    side.type  = types[i];
                    side.index = idxs[i];
                    changed    = true;
                }
            }
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    attachTooltip( "Source for this side: a stored snapshot, the live solver state, or a\n"
                   "snapshot of a loaded .phoenix project." );
    return changed;
}

void SnapshotCompareWindow::renderFieldCanvas( GuiContext& ctx, PixelImage& img, ImVec2 avail,
                                               bool interactive,
                                               const Type::host_vector<Type::complex>& data,
                                               double vmin, double vmax, DisplayMode mode ) {
    if ( !img.tex ) { ImGui::Dummy( avail ); return; }

    const float   full_h  = std::max( 10.f, avail.y );
    // Reserve outside-the-image space for the axis ticks/labels when shown.
    const float   axis_margin_l = show_axis_ticks_ ? 46.f : 0.f;
    const float   axis_margin_b = show_axis_ticks_ ? 22.f : 0.f;
    const auto    layout  = computeLetterboxLayoutInset( avail, img.width, img.height, square_aspect_,
                                                         axis_margin_l, axis_margin_b );
    const ImVec2  cursor0 = ImGui::GetCursorScreenPos();
    const ImVec2  img_cursor( cursor0.x + layout.cursor_offset.x, cursor0.y + layout.cursor_offset.y );
    const ImVec2  img_p1( img_cursor.x + layout.img_size.x, img_cursor.y + layout.img_size.y );
    const float   uv_size = 1.0f / zoom_;
    const ImVec2  uv0( pan_u_, 1.0f - pan_v_ );
    const ImVec2  uv1( pan_u_ + uv_size, 1.0f - pan_v_ - uv_size );

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if ( square_aspect_ )
        dl->AddRectFilled( cursor0, ImVec2( cursor0.x + avail.x, cursor0.y + avail.y ),
                           ImGui::GetColorU32( ImGuiCol_WindowBg ) );

    // ImGui asserts on a zero-size item; a squeezed pane can report avail.x == 0.
    ImGui::InvisibleButton( "##canvas", ImVec2( std::max( 1.f, avail.x ), full_h ) );
    const bool is_hovered = ImGui::IsItemHovered();
    const bool is_active  = ImGui::IsItemActive();

    dl->AddImage( img.imguiTextureId(), img_cursor, img_p1, uv0, uv1 );

    const ImVec2 mouse    = ImGui::GetIO().MousePos;
    const bool   in_image = mouse.x >= img_cursor.x && mouse.x <= img_p1.x
                         && mouse.y >= img_cursor.y && mouse.y <= img_p1.y;

    if ( interactive )
        applyZoomPanInteraction( zoom_, pan_u_, pan_v_, img_cursor, layout.img_size,
                                 is_hovered, is_active, in_image, /*allow_pan=*/true );

    if ( show_colorbar_ ) {
        auto& cp = ctx.colormaps.resolve( colormap_idx_, isPhase( mode ) );
        drawColorbar( dl, cp, img_cursor, img_p1, layout.img_size, vmin, vmax );
    }
    if ( show_axis_ticks_ && img.width > 0 && img.height > 0 )
        drawAxisTicksOutside( dl, img_cursor, img_p1, layout.img_size, zoom_, pan_u_, pan_v_,
                              (float)ctx.system().p.L_x, (float)ctx.system().p.L_y );
    if ( zoom_ > 1.01f )
        drawMinimap( dl, img.imguiTextureId(), img_cursor, img_p1, layout.img_size,
                     zoom_, pan_u_, pan_v_ );

    if ( is_hovered && in_image ) {
        const float cur_uv = 1.0f / zoom_;
        const float frac_c = std::clamp( ( mouse.x - img_cursor.x ) / std::max( 1.f, layout.img_size.x ), 0.f, 1.f );
        const float frac_r = std::clamp( ( mouse.y - img_cursor.y ) / std::max( 1.f, layout.img_size.y ), 0.f, 1.f );
        const int   ci = std::clamp( (int)( ( pan_u_ + frac_c * cur_uv ) * img.width ), 0, img.width - 1 );
        const int   ri = std::clamp( (int)( ( pan_v_ + frac_r * cur_uv ) * img.height ), 0, img.height - 1 );
        if ( !data.empty() ) {
            const size_t idx = (size_t)ri * img.width + ci;
            const double val = complexComponent( data[idx], mode );
            const double x_phys = ( ci + 0.5 ) * (double)ctx.system().p.L_x / img.width - 0.5 * (double)ctx.system().p.L_x;
            const double y_phys = ( ri + 0.5 ) * (double)ctx.system().p.L_y / img.height - 0.5 * (double)ctx.system().p.L_y;
            ImGui::SetTooltip( "x = %.3f\ny = %.3f\nval = %.4e", x_phys, y_phys, val );
        }
    }
}

void SnapshotCompareWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 780.f, 660.f ), ImGuiCond_FirstUseEver );
    // NoScrollWithMouse: the three canvases each consume the mouse-wheel for
    // zoom, so the window must not also scroll on wheel — a wheel-over-a-plot
    // zoom is the intent. Rolling the panel uses the scrollbar.
    if ( !beginWindow( ctx, "Snapshot Compare##snapcmp", &open, ImGuiWindowFlags_NoScrollWithMouse ) ) {
        endWindow();
        return;
    }

    bool changed = false;

    // All controls are gathered first, then ONE rebuild is run at the end.
    // Sources / Display / Live refresh / Difference are the setting groups; the
    // read-only Metrics table and the plots below stay inline.

    // Live-source auto-refresh, mirroring the FftCadence convention.
    const bool has_live   = ( side_a_.type == SourceType::Live ) || ( side_b_.type == SourceType::Live );
    const bool has_solver = ctx.hasSolver();

    // --- group bodies -------------------------------------------------------
    auto body_sources = [&]() {
        changed |= renderSourceCombo( ctx, "##cmp_srca", side_a_ );
        changed |= renderSourceCombo( ctx, "##cmp_srcb", side_b_ );

        const std::vector<FieldEntry> fields = buildFieldEntries();
        int cur = 0;
        for ( int i = 0; i < (int)fields.size(); ++i )
            if ( fields[i].name == field_ ) { cur = i; break; }
        if ( !fields.empty() && field_.empty() ) field_ = fields[cur].name;

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Field" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 150.f );
        if ( !fields.empty() && ImGui::BeginCombo( "##cmp_field", fields[cur].label.c_str() ) ) {
            for ( int i = 0; i < (int)fields.size(); ++i ) {
                const bool sel = ( i == cur );
                if ( ImGui::Selectable( fields[i].label.c_str(), sel ) ) {
                    field_  = fields[i].name;
                    changed = true;
                }
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    };

    auto body_display = [&]() {
        if ( ctx.colormaps.combo( "##cmp_cmap", colormap_idx_ ) ) changed = true;
        ImGui::SameLine();
        {
            ImGui::SetNextItemWidth( 90.f );
            if ( displayModeCombo( "##cmp_dmode", display_mode_ ) ) changed = true;
            attachTooltip( "How to visualize the complex field" );
        }
        ImGui::SameLine();
        if ( toggleChip( "Square", square_aspect_, Theme::accent() ) ) changed = true;
        attachTooltip( "Letterbox so grid pixels stay square (vs. stretching to fill)" );

        ImGui::TextDisabled( "View" );
        ImGui::SameLine();
        if ( toggleChip( "Log", log_scale_, Theme::accent() ) ) changed = true;
        ImGui::SameLine();
        if ( toggleChip( "FFT shift", fft_shift_, Theme::accent() ) ) changed = true;
        ImGui::SameLine();
        if ( toggleChip( "Colorbar", show_colorbar_, Theme::accent() ) ) changed = true;
        ImGui::SameLine();
        if ( toggleChip( "Axes", show_axis_ticks_, Theme::accent() ) ) changed = true;
        ImGui::SameLine();
        if ( ghostButton( ICON_ROTATE_LEFT "  Reset view##cmprv" ) ) { zoom_ = 1.f; pan_u_ = pan_v_ = 0.f; }
        ImGui::SameLine();
        if ( ghostButton( "Refresh sources##cmprefresh" ) ) dirty_ = true;
        attachTooltip( "Re-sample a Live source under a solver pause. Stored snapshots are static and "
                       "re-read from RAM on the next rebuild." );
    };

    auto body_live = [&]() {
        {
            ScopedDisabled lock( !has_solver );
            constexpr float kSpinR = 6.f;
            const ImVec2    row    = ImGui::GetCursorScreenPos();
            const bool      spinning = live_refresh_ && has_live;
            spinner_nextdot_ -= spinning ? 0.07f : 0.010f;
            const ImColor spin_col = spinning ? ImColor( Theme::withAlpha( Theme::text(), 0.95f ) )
                                             : ImColor( Theme::withAlpha( Theme::textDim(), 0.8f ) );
            spinner_phase_ += ImGui::GetIO().DeltaTime * ( spinning ? 2.f : 0.35f );
            const double now   = ImGui::GetTime();
            const float  speed = ( now > 1e-4 ) ? (float)( spinner_phase_ / now ) : 0.f;
            ImGui::SetCursorScreenPos(
                ImVec2( row.x, row.y + ImGui::GetFrameHeight() * 0.5f - kSpinR -
                                    ImGui::GetStyle().FramePadding.y ) );
            ImSpinner::SpinnerDots( "##cmp_refresh_spinner", &spinner_nextdot_, kSpinR, 2.f,
                                    spin_col, speed, 8 );
            ImGui::SetCursorScreenPos(
                ImVec2( row.x + 2.f * kSpinR + ImGui::GetStyle().ItemSpacing.x, row.y ) );

            if ( toggleChip( "Live refresh##cmplive", live_refresh_, Theme::accent() ) ) {
                if ( live_refresh_ ) refresh_last_ = FftClock::now(); // avoid an instant fire
            }
            attachTooltip( "Automatically re-sample a Live source under a solver pause. Stored "
                           "snapshots are static and re-read only on a source change." );
        }

        ImGui::SameLine();
        if ( fftCadenceRow( "##cmprefresh_cad", refresh_cadence_ ) ) { /* cadence is pure UI */ }
        attachTooltip( "Refresh cadence for a Live source: every rendered frame, or on an "
                       "interval (seconds)." );
    };

    auto body_difference = [&]() {
        static const char* delta_names[] = { "A - B", "|A| - |B|", "phaseA - phaseB", "|A|^2 - |B|^2" };
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Delta" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 150.f );
        if ( ImGui::Combo( "##cmp_deltakind", &delta_kind_, delta_names, 4 ) ) changed = true;
        if ( ( (Analysis::DeltaKind)delta_kind_ ) == Analysis::DeltaKind::Complex ) {
            static const char* delta_disp[] = { "|.|", "|.|^2", "Re" };
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 110.f );
            if ( ImGui::Combo( "##cmp_deltadisp", &delta_display_, delta_disp, 3 ) ) changed = true;
        }
        ImGui::SameLine();
        if ( toggleChip( "Normalize", normalize_, Theme::accent() ) ) changed = true;
        attachTooltip( "Normalize scales the difference by the larger amplitude so it reads as a\n"
                       "relative change (absolute values still label the colorbar)." );
    };

    ImGui::SeparatorText( "Sources" );
    body_sources();

    ImGui::SeparatorText( "Display" );
    body_display();

    ImGui::SeparatorText( "Live refresh" );
    body_live();

    ImGui::SeparatorText( "Difference" );
    body_difference();

    // The cadence gate is a background auto-refresh, independent of the controls
    // above: the live-refresh toggle in the Live refresh group must keep firing
    // even when the user is not looking at it. Mirrors the tracked_cuts FFT
    // pattern (row in the controls, gate in the hot path).
    if ( live_refresh_ && has_live && has_solver &&
         fftCadenceDue( refresh_cadence_, refresh_last_, /*force=*/false ) )
        dirty_ = true;

    if ( dirty_ || changed ) {
        rebuild( ctx );
        dirty_ = false;
    }

    // Capture the plot area once so the three canvases get deterministic
    // extents (GetContentRegionAvail shrinks as widgets consume space, which
    // would otherwise starve a later column).
    const ImVec2 plot_region = ImGui::GetContentRegionAvail();

    {
        const float third_w  = ( plot_region.x - 2.f * ImGui::GetStyle().ItemSpacing.x ) / 3.f;
        const float canvas_h = std::max( 80.f, plot_region.y * plot_split_ );
        const ImVec2 sub( third_w, canvas_h );

        // Header row: three labels on one line, so the canvases below align.
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "A" );
        ImGui::SameLine();
        ImGui::TextDisabled( "%s", a_label_.empty() ? "no source" : a_label_.c_str() );
        ImGui::SameLine();
        ImGui::TextDisabled( "[%zu x %zu]", a_N_, a_Nr_ );
        ImGui::SameLine();
        ImGui::TextUnformatted( "B" );
        ImGui::SameLine();
        ImGui::TextDisabled( "%s", b_label_.empty() ? "no source" : b_label_.c_str() );
        ImGui::SameLine();
        ImGui::TextDisabled( "[%zu x %zu]", b_N_, b_Nr_ );
        ImGui::SameLine();
        ImGui::TextUnformatted( "\xCE\x94" ); // Δ
        ImGui::SameLine();
        if ( has_delta_ )
            ImGui::TextDisabled( "max %.3e", delta_raw_max_ );
        else
            ImGui::TextDisabled( "n/a" );

        // Canvas row: A, B, Δ side by side (linked zoom/pan shares one state).
        ImGui::PushID( 1 );
        renderFieldCanvas( ctx, img_a_, sub, true, a_disp_, a_raw_min_, a_raw_max_,
                           (DisplayMode)display_mode_ );
        ImGui::PopID();
        ImGui::SameLine();
        ImGui::PushID( 2 );
        renderFieldCanvas( ctx, img_b_, sub, false, b_disp_, b_raw_min_, b_raw_max_,
                           (DisplayMode)display_mode_ );
        ImGui::PopID();
        ImGui::SameLine();
        ImGui::PushID( 3 );
        if ( has_delta_ )
            renderFieldCanvas( ctx, img_delta_, sub, true, delta_disp_,
                               delta_raw_min_, delta_raw_max_, deltaDisplayMode() );
        else
            ImGui::TextWrapped( "Select two compatible sources (equal grid) to compute a difference." );
        ImGui::PopID();

        if ( has_a_ && has_b_ && ( a_N_ != b_N_ || a_Nr_ != b_Nr_ ) )
            ImGui::TextWrapped( "Grid sizes differ (A: %zu x %zu, B: %zu x %zu) — the difference panel "
                                "and metrics require equal grids.",
                                a_N_, a_Nr_, b_N_, b_Nr_ );

        // Draggable divider between the plots and the metrics row. Dragging it
        // scales the plot region (plot_split_); the metrics take the rest.
        ImGui::InvisibleButton( "##cmp_splitter", ImVec2( -1.f, 8.f ) );
        if ( ImGui::IsItemActive() && plot_region.y > 0.f )
            plot_split_ -= ImGui::GetIO().MouseDelta.y / plot_region.y;
        plot_split_ = std::clamp( plot_split_, 0.15f, 0.85f );
        if ( ImGui::IsItemHovered() )
            ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeNS );
        ImGui::Separator();
    }

    if ( metrics_valid_ ) {
        if ( ImGui::CollapsingHeader( "Metrics", ImGuiTreeNodeFlags_DefaultOpen ) ) {
            if ( ImGui::BeginTable( "##cmp_metrics", 2, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg ) ) {
                ImGui::TableSetupColumn( "Metric", ImGuiTableColumnFlags_WidthStretch );
                ImGui::TableSetupColumn( "Value", ImGuiTableColumnFlags_WidthStretch );
                ImGui::TableHeadersRow();

                auto row = [&]( const char* name, const char* fmt, double v ) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex( 0 );
                    ImGui::TextUnformatted( name );
                    ImGui::TableSetColumnIndex( 1 );
                    char buf[64];
                    snprintf( buf, sizeof( buf ), fmt, v );
                    ImGui::TextUnformatted( buf );
                };

                row( "L2 diff ||A-B||",   "%.6e", metrics_.l2_diff );
                row( "L2 norm ||A||",     "%.6e", metrics_.l2_norm_a );
                row( "L2 norm ||B||",     "%.6e", metrics_.l2_norm_b );
                row( "Max abs deviation", "%.6e", metrics_.max_abs_dev );
                row( "Overlap |<A|B>|^2", "%.8f", metrics_.overlap );
                if ( metrics_.has_energy ) {
                    row( "Energy difference", "%.6e", metrics_.energy_diff );
                } else {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex( 0 );
                    ImGui::TextUnformatted( "Energy difference" );
                    ImGui::TableSetColumnIndex( 1 );
                    ImGui::TextDisabled( "n/a" );
                }
                ImGui::EndTable();
            }
        }
        if ( metrics_.has_energy )
            ImGui::TextDisabled( "overlap = 1 and diff = 0 for identical fields; energy uses a documented "
                                 "GP approximation." );
        else
            ImGui::TextDisabled( "overlap = 1 and diff = 0 for identical fields; this system declares no "
                                 "energy functional, so the energy row is omitted." );
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
