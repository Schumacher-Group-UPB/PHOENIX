#ifdef SFML_RENDER

#include "gui/envelope/envelope_editor_window.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include "imgui.h"
#include "implot.h"
#include "solver/solver.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/envelope/envelope_model.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

namespace {
// The centre offset a component's movement produces at time `t`, for the
// trajectory plot. Mirrors Envelope::evaluateEnvelopeMove / evaluateCustomMove.
void moveOffsetAt( const SpatialComponentEdit& c, Type::real t, Type::real& ox, Type::real& oy ) {
    if ( c.move_idx == 5 ) {
        const std::vector<Type::real> pts( c.move_points.begin(), c.move_points.end() );
        evaluateCustomMove( pts, t, ox, oy );
        return;
    }
    const EnvelopeMoveState mv = evaluateEnvelopeMove(
        static_cast<Envelope::Move>( c.move_idx ), c.move_p1, c.move_p2, c.move_p3, c.move_p4, t );
    ox = mv.offset_x;
    oy = mv.offset_y;
}

// Widget set for editing a NoiseState. Used from exactly one place: the noise
// parameters of a noise-layer component (regular layers cannot carry noise, so
// the ids below are unambiguous per component). `markDirty` fires on any edit.
void renderNoiseParams( NoiseState& ns, const std::function<void()>& markDirty ) {
    static const char* noise_type_names[] = { "Uniform", "Gaussian", "Correlated" };
    ImGui::SetNextItemWidth( 120.f );
    if ( ImGui::Combo( "Type##nt", &ns.type_idx, noise_type_names, 3 ) ) markDirty();
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::DragFloat( "Amp##na", &ns.amplitude, 1e-4f, 0.f, 1e9f, "%.3e" ) ) markDirty();
    attachTooltip( "Uniform: max absolute value; Gaussian/Correlated: std-dev." );
    if ( ns.type_idx == 2 ) {
        ImGui::SetNextItemWidth( 140.f );
        if ( ImGui::DragFloat( "Corr.##nc", &ns.correlation_length, 0.01f, 0.f, 1000.f, "%.2f" ) ) markDirty();
        attachTooltip( "Spatial correlation length (same units as L_x / L_y)." );
    }
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::InputInt( "Seed##ns", &ns.seed ) ) {
        if ( ns.seed < 0 ) ns.seed = 0;
        ns.last_used_seed = 0;
        markDirty();
    }
    attachTooltip( "0 = new random seed each preview rebuild." );
    ImGui::SameLine();
    if ( ghostButton( "Re-roll##nr" ) ) { ns.last_used_seed = 0; markDirty(); }
    if ( ns.last_used_seed != 0 )
        ImGui::TextDisabled( "seed: %u", ns.last_used_seed );
}

// Two-column table used by every component-editor section: a fixed 90 px label
// column (WidthFixed) plus a stretched field column. Rows are emitted with the
// tableFloatRow / tableIntRow / tableRadioRow helpers from plot_controls.hpp.
bool beginComponentTable( const char* id ) {
    if ( !ImGui::BeginTable( id, 2, ImGuiTableFlags_SizingStretchProp ) ) return false;
    ImGui::TableSetupColumn( "##lbl", ImGuiTableColumnFlags_WidthFixed, 90.f );
    ImGui::TableSetupColumn( "##val", ImGuiTableColumnFlags_WidthStretch );
    return true;
}

// Small chain-toggle shown after a linkable field's label. Highlighted while
// the link is on. `label` must carry a unique "##id" suffix (table cells share
// one id stack per column, so per-row uniqueness is required).
void linkToggle( const char* label, bool& link ) {
    (void)toggleChip( label, link, Theme::accent() );
    attachTooltip( "Edit both together" );
}

// Two-column row with a chain-toggle after the label. When `link` is on and the
// field changes, the caller must propagate the value to the partner field (this
// helper only reports the change).
bool tableFloatRowLinked( const char* label, const char* id, const char* link_id,
                          bool& link, float& v ) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::TextUnformatted( label );
    ImGui::SameLine();
    linkToggle( link_id, link );
    ImGui::TableSetColumnIndex( 1 );
    ImGui::SetNextItemWidth( -1.f );
    return dragOrEditFloat( id, &v, 0.f, 0.f, 0.f );
}

// One flag checkbox that moves to a new line if the next one would overflow the
// remaining row width (used for the type-flag row in the Shape section).
// `label` must carry a "##id" suffix.
bool flagCheckbox( bool& first, const char* label, bool& flag ) {
    if ( !first ) {
        const float w = ImGui::GetFrameHeight()
                      + ImGui::CalcTextSize( label ).x
                      + ImGui::GetStyle().ItemSpacing.x;
        if ( ImGui::GetContentRegionAvail().x < w ) ImGui::NewLine();
        else                                       ImGui::SameLine();
    }
    const bool changed = ImGui::Checkbox( label, &flag );
    first = false;
    return changed;
}

} // namespace

void EnvelopeEditorManager::add( GuiContext& ctx ) {
    const int W  = (int)ctx.system().p.N_c;
    const int H  = (int)ctx.system().p.N_r;
    const int id = next_id_++;

    EnvelopeEditorPanel p;
    p.panel_id      = id;
    p.open          = true;
    p.title         = "Envelope Editor##enved_" + std::to_string( id );
    p.saved_dock_id = ctx.dock.default_dock_id;
    p.preview.init( W, H );

    // The Mode window's "Build matrix…" opens a reference-mode panel: start from
    // an empty component list and offer "Save as mode reference…" instead of
    // "Apply to Matrix". Keep a valid target so the preview + polarization work.
    if ( ctx.request_mode_build ) {
        ctx.request_mode_build = false;
        p.reference_mode  = true;
        p.reference_name  = "mode_reference_" + std::to_string( id );
        p.title           = "Mode Reference##moderef_" + std::to_string( id );
        p.selected_target = ctx.envelopes.firstAvailable();
        p.components.clear();
        p.components.emplace_back();
        p.selected_component = 0;
        p.preview_dirty      = true;
        panels.push_back( std::move( p ) );
        return;
    }

    // loadMatrixSnapshot reads host data (deviceToHostSync) — park the solver.
    p.selected_target = ctx.envelopes.firstAvailable();
    if ( ctx.envelopes.validIndex( p.selected_target ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        populatePanelFromEnvelope( p, ctx.envelopes[p.selected_target] );
        loadMatrixSnapshot( p, ctx.envelopes[p.selected_target] );
    }

    p.preview_dirty = true;
    panels.push_back( std::move( p ) );
}

void EnvelopeEditorManager::removeClosed() {
    panels.erase(
        std::remove_if( panels.begin(), panels.end(),
                        []( const EnvelopeEditorPanel& p ) { return !p.open; } ),
        panels.end() );
}

void EnvelopeEditorManager::renderPanel( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    const bool was_dirty = p.preview_dirty;
    rebuildPreview( ctx, p );
    if ( p.live_apply && was_dirty )
        applyToMatrix( ctx, p, /*push_revision=*/false );

    if ( p.saved_dock_id != 0 )
        ImGui::SetNextWindowDockID( p.saved_dock_id, ImGuiCond_Appearing );
    ImGui::SetNextWindowSize( ImVec2( 900, 620 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, p.title.c_str(), &p.open ) ) {
        endWindow();
        return;
    }
    // Keep the last real dock node: a window rendered outside the main
    // dockspace (popped out into its own OS window) reports node 0, which
    // would otherwise erase where it should return to.
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() )
        p.saved_dock_id = dock_id;

    renderLeftColumn( ctx, p );
    ImGui::SameLine();
    renderPreviewColumn( ctx, p );

    endWindow();
}

void EnvelopeEditorManager::renderLeftColumn( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    auto& registry = ctx.envelopes;

    const float avail_x = ImGui::GetContentRegionAvail().x;
    const float left_w  = avail_x * 0.38f;

    ImGui::BeginChild( "##enved_left", ImVec2( left_w, 0 ), false );

    // Pin the footer (Apply / Live / Revisions) below a scrolling body so the
    // apply controls never move as sections expand and a long component list
    // can never push them off-screen.
    const int   footer_rows = p.last_apply_status.empty() ? 2 : 3;
    const float footer_h = ImGui::GetFrameHeightWithSpacing() * footer_rows
                         + ImGui::GetStyle().ItemSpacing.y;

    ImGui::BeginChild( "##env_body", ImVec2( 0, -footer_h ), ImGuiChildFlags_None );

    {
        ImGui::TextUnformatted( "Target matrix:" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( -1.f );
        const char* preview = ( !registry.validIndex( p.selected_target ) ) ? "---"
            : registry[p.selected_target].label.c_str();
        if ( ImGui::BeginCombo( "##envtarget", preview ) ) {
            for ( int i = 0; i < registry.count(); i++ ) {
                const auto& d = registry[i];
                if ( !d.available ) {
                    ScopedDisabled lock( true );
                    ImGui::Selectable( d.label.c_str(), false );
                    if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                        ImGui::SetTooltip( "%s", d.unavail_reason.c_str() );
                } else {
                    bool sel = ( p.selected_target == i );
                    if ( ImGui::Selectable( d.label.c_str(), sel ) ) {
                        ScopedSolverPause pause( ctx.solver_ctl );
                        p.selected_target = i;
                        populatePanelFromEnvelope( p, d );
                        loadMatrixSnapshot( p, d );
                    }
                    if ( sel ) ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    ImGui::Separator();

    {
        ImGui::TextUnformatted( "Compute:" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::Combo( "##env_compute", &p.compute_mode_idx, kComputeModeNames, 3 ) )
            p.preview_dirty = true;
        attachTooltip( "How the spatial envelope is evaluated:\n"
                       "  auto   - cached matrix, or device-inline when a component moves\n"
                       "  cached - fill the matrix once (host/device), load it each step\n"
                       "  device - recompute the envelope inside the physics kernel every step\n"
                       "A moving envelope cannot be cached: 'cached' + motion resolves to 'device'." );
    }

    {
        ImGui::TextUnformatted( "Spatial components:" );
        // Bordered fixed-height child so a run with many components does not
        // push the component editor off-screen; add/remove/disable are compact
        // SmallButtons on one row.
        const float list_h = 5 * ImGui::GetTextLineHeightWithSpacing();
        ImGui::BeginChild( "##env_complist", ImVec2( 0, list_h ), ImGuiChildFlags_Borders );
        if ( ImGui::BeginListBox( "##complist", ImVec2( -1, list_h - 2 * ImGui::GetTextLineHeightWithSpacing() ) ) ) {
            for ( int i = 0; i < (int)p.components.size(); i++ ) {
                const auto& c = p.components[i];
                char buf[96];
                const char* prefix = c.is_noise_layer ? "[N]" : ( c.locked ? "[L]" : ( c.enabled ? "   " : "[X]" ) );
                snprintf( buf, sizeof( buf ), "%s[%d] amp=%.2f  (%.1f,%.1f)  %.2f×%.2f",
                          prefix, i, c.amp, c.x, c.y, c.width_x, c.width_y );
                bool sel = ( p.selected_component == i );
                if ( ImGui::Selectable( buf, sel ) )
                    p.selected_component = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndListBox();
        }
        if ( ghostButton( "+ Add" ) ) {
            p.components.emplace_back();
            p.components.back().temporals.push_back( TemporalComponentEdit{} );
            p.selected_component = (int)p.components.size() - 1;
            p.preview_dirty = true;
        }
        ImGui::SameLine();
        if ( dangerButton( "- Remove" ) && p.selected_component >= 0 && p.selected_component < (int)p.components.size() ) {
            p.components.erase( p.components.begin() + p.selected_component );
            p.selected_component = std::min( p.selected_component, (int)p.components.size() - 1 );
            p.preview_dirty = true;
        }
        ImGui::SameLine();
        if ( p.selected_component >= 0 && p.selected_component < (int)p.components.size() ) {
            auto& sc = p.components[p.selected_component];
            if ( toggleChip( sc.enabled ? "Disable##envcomp_toggle" : "Enable##envcomp_toggle",
                             sc.enabled, Theme::accent() ) ) {
                p.preview_dirty = true;
            }
        }
        ImGui::EndChild();
    }

    if ( p.selected_component >= 0 && p.selected_component < (int)p.components.size() )
        renderComponentEditor( ctx, p );

    ImGui::EndChild(); // ##env_body (scrolling body)

    if ( p.reference_mode ) {
        const float avail = ImGui::GetContentRegionAvail().x;
        if ( accentButton( "Save as mode reference...", ImVec2( avail, 0 ) ) ) {
            const std::string dir  = ctx.system().filehandler.workspacePath;
            const std::string path = pickMatrixSavePath( dir, p.reference_name + ".npy" );
            if ( !path.empty() ) savePanelMatrix( ctx, p, path );
        }
        attachTooltip( "Evaluate this envelope into a standalone matrix, save it to the workspace, "
                       "and use it as a Mode-analysis reference." );
    } else {
        const float avail = ImGui::GetContentRegionAvail().x;
        const float btn_w = avail * 0.65f;
        if ( accentButton( ICON_FLOPPY "  Apply to Matrix", ImVec2( btn_w, 0 ) ) ) {
            applyToMatrix( ctx, p );

            if ( ctx.envelopes.validIndex( p.selected_target ) ) {
                const auto& desc = ctx.envelopes[p.selected_target];
                if ( desc.source_env && desc.source_env->size() > 0 ) {
                    std::string key = desc.label;
                    // Strip polarization suffix (e.g. "pulse+" → "pulse")
                    if ( !key.empty() && ( key.back() == '+' || key.back() == '-' ) )
                        key.pop_back();
                    ctx.timeline_recorder.record(
                        EventCategory::Envelope, key,
                        desc.source_env->toRunstring( key ),
                        ctx.system().iteration, ctx.system().p.t );
                }
            }
        }
        ImGui::SameLine();
        bool live_apply_before = p.live_apply;
        (void)labeledSwitch( "Live", p.live_apply, "##live_apply" );
        attachTooltip( "When active, every parameter change is immediately applied to the GPU matrix (no revision saved)." );
        if ( p.live_apply && !live_apply_before && !p.live_apply_warned )
            ImGui::OpenPopup( "live_apply_warning##lw" );
        if ( ImGui::BeginPopupModal( "live_apply_warning##lw", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
            ImGui::Text( "Live Apply enabled" );
            ImGui::Separator();
            ImGui::TextWrapped( "Every preview rebuild will immediately overwrite the GPU matrix.\n"
                                "This bypasses the revision history and cannot be undone.\n"
                                "Disable Live Apply and click 'Apply to Matrix' for a tracked change." );
            ImGui::Separator();
            if ( accentButton( "OK, continue##lw_ok", ImVec2( 140, 0 ) ) ) {
                p.live_apply_warned = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if ( ghostButton( "Cancel##lw_cancel", ImVec2( 100, 0 ) ) ) {
                p.live_apply = false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }
    if ( !p.last_apply_status.empty() )
        ImGui::TextDisabled( "%s", p.last_apply_status.c_str() );

    // "Revisions" opens the revision-list popup; a plain button keeps the footer
    // at a fixed height no matter how many revisions exist.
    if ( ghostButton( "Revisions" ) )
        ImGui::OpenPopup( "env_revisions_popup" );
    if ( ImGui::BeginPopup( "env_revisions_popup" ) ) {
        const float popup_w = 320.f;
        if ( ImGui::BeginListBox( "##revlist", ImVec2( popup_w, 120.f ) ) ) {
            for ( int i = 0; i < (int)p.revisions.size(); i++ ) {
                bool sel = ( i == p.selected_revision );
                if ( ImGui::Selectable( p.revisions[i].label.c_str(), sel ) )
                    p.selected_revision = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndListBox();
        }
        const bool has_sel = ( p.selected_revision >= 0
                             && p.selected_revision < (int)p.revisions.size() );
        {
            ScopedDisabled lock( !has_sel );
            if ( ghostButton( "Preview##rev_prev", ImVec2( popup_w, 0 ) ) && has_sel ) {
                // Load the revision's parameters into the editor and rebuild the preview without
                // applying it to the GPU matrix.  The user can still Restore or discard from there.
                applyRevision( p, p.selected_revision );
                ImGui::CloseCurrentPopup();
            }
            if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                ImGui::SetTooltip( "Load this revision into the editor and rebuild the preview without writing to the GPU" );
            if ( accentButton( "Restore (Apply)##rev", ImVec2( popup_w, 0 ) ) && has_sel ) {
                applyRevision( p, p.selected_revision );
                applyToMatrix( ctx, p, /*push_revision=*/true );
                ImGui::CloseCurrentPopup();
            }
            if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                ImGui::SetTooltip( "Load this revision and immediately apply it to the GPU matrix" );
        }
        ImGui::EndPopup();
    }

    ImGui::EndChild(); // left column
}

void EnvelopeEditorManager::applyRevision( EnvelopeEditorPanel& p, int idx ) {
    if ( idx < 0 || idx >= (int)p.revisions.size() ) return;
    const auto& rev      = p.revisions[idx];
    p.components         = rev.components; // temporal is embedded per-component
    p.selected_component = p.components.empty() ? -1 : 0;
    p.preview_dirty      = true;
}

void EnvelopeEditorManager::renderComponentEditor( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    auto& c = p.components[p.selected_component];
    ImGui::Separator();
    ImGui::TextUnformatted( "Component parameters:" );

    auto markDirty = [&]() { p.preview_dirty = true; };

    {
        if ( labeledSwitch( "Lock", c.locked, "##complock" ) ) markDirty();
        attachTooltip( "Prevent this component from being moved or resized via the preview canvas." );
        ImGui::SameLine();
        ImGui::Spacing(); ImGui::SameLine();

        int layer_type = c.is_noise_layer ? 1 : 0;
        const SegmentItem layer_type_items[] = { { "Regular", Theme::accent() }, { "Noise", Theme::accent() } };
        if ( segmentedSingle( "##compltype", layer_type_items, 2, layer_type ) ) {
            // A component is EITHER a spatial envelope layer OR a noise layer,
            // so is_noise_layer is the single source of truth (there is no
            // NoiseState::enabled that could disagree).
            c.is_noise_layer = ( layer_type == 1 );
            markDirty();
        }
    }

    ScopedDisabled lock( c.locked );

    // --- collapsible section bodies -------------------------------------------
    auto body_shape = [&]() {
        if ( beginComponentTable( "##env_shape" ) ) {
            if ( tableFloatRow( "Amplitude", "##amp", c.amp ) ) markDirty();
            if ( tableFloatRowLinked( "Width X", "##wx", "=##wx_link", c.link_width, c.width_x ) ) {
                if ( c.link_width ) c.width_y = c.width_x;
                markDirty();
            }
            if ( tableFloatRow( "Width Y", "##wy", c.width_y ) ) markDirty();
            if ( tableFloatRow( "Exponent", "##exp", c.exponent ) ) markDirty();
            // Type flags on one row, wrapping when narrow (each keeps its own id).
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::TextUnformatted( "Flags" );
            ImGui::TableSetColumnIndex( 1 );
            bool first = true;
            if ( flagCheckbox( first, "Gauss##fg",    c.flag_gauss    ) ) markDirty();
            if ( flagCheckbox( first, "Ring##fr",     c.flag_ring     ) ) markDirty();
            if ( flagCheckbox( first, "NoDivide##fn", c.flag_noDivide ) ) markDirty();
            if ( flagCheckbox( first, "OuterExp##fo", c.flag_outerExp ) ) markDirty();
            if ( flagCheckbox( first, "Local##fl",    c.flag_local    ) ) markDirty();
            ImGui::EndTable();
        }
    };

    auto body_place = [&]() {
        if ( beginComponentTable( "##env_place" ) ) {
            if ( tableFloatRowLinked( "Center X", "##cx", "=##cx_link", c.link_center, c.x ) ) {
                if ( c.link_center ) c.y = c.x;
                markDirty();
            }
            if ( tableFloatRow( "Center Y", "##cy", c.y ) ) markDirty();
            ImGui::EndTable();
        }
    };

    auto body_phase = [&]() {
        if ( beginComponentTable( "##env_phase" ) ) {
            if ( tableFloatRowLinked( "k0_x", "##k0x", "=##k0x_link", c.link_k0, c.k0_x ) ) {
                if ( c.link_k0 ) c.k0_y = c.k0_x;
                markDirty();
            }
            if ( tableFloatRow( "k0_y", "##k0y", c.k0_y ) ) markDirty();
            if ( tableIntRow( "Charge m", "##m", c.m ) ) markDirty();
            ImGui::EndTable();
        }
    };

    auto body_movement = [&]() {
        if ( beginComponentTable( "##env_move" ) ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::TextUnformatted( "Move" );
            ImGui::TableSetColumnIndex( 1 );
            ImGui::SetNextItemWidth( 130.f );
            if ( ImGui::Combo( "##move_kind", &c.move_idx, kMoveNames, 5 ) ) markDirty();
            attachTooltip( "Spatial movement over time (x,y):\n"
                           "  none      - static\n"
                           "  linear    - vx vy (drift)\n"
                           "  orbit     - radius omega (circular)\n"
                           "  oscillate - ax ay omega\n"
                           "  rotate    - omega (spin the profile)\n"
                           "  custom    - piecewise-linear (t,x,y) points (string or file)\n"
                           "A moving component makes the slot compute on the device." );
            const int arity = moveArity( c.move_idx );
            static const char* s_labels[4][3] = {
                { "", "", "" },
                { "vx", "vy", "" },
                { "radius", "omega", "" },
                { "ax", "ay", "omega" },
            };
            float* vals[4] = { &c.move_p1, &c.move_p2, &c.move_p3, &c.move_p4 };
            for ( int a = 0; a < arity; ++a ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::Text( "%s", c.move_idx == 4 ? "omega" : s_labels[c.move_idx][a] );
                ImGui::TableSetColumnIndex( 1 );
                ImGui::PushID( a );
                if ( dragOrEditFloat( "##move_p", vals[a], 0.1f, 0.f, 0.f, "%.4f" ) ) markDirty();
                ImGui::PopID();
            }
            ImGui::EndTable();
        }

        // Custom path: an editable list of (t, x, y) points (or a file).
        if ( c.move_idx == 5 ) {
            ImGui::SeparatorText( "Custom path (t, x, y)" );
            if ( !c.move_path.empty() )
                ImGui::TextDisabled( "from file: %s", c.move_path.c_str() );
            int remove_idx = -1;
            const int npts = (int)c.move_points.size() / 3;
            for ( int pi = 0; pi < npts; ++pi ) {
                ImGui::PushID( pi );
                float pv[3] = { c.move_points[pi * 3 + 0], c.move_points[pi * 3 + 1], c.move_points[pi * 3 + 2] };
                bool  changed = false;
                static const char* cell_ids[3] = { "##pt_t", "##pt_x", "##pt_y" };
                for ( int k = 0; k < 3; ++k ) {
                    ImGui::SetNextItemWidth( 68.f );
                    changed |= dragOrEditFloat( cell_ids[k], &pv[k], 0.1f, 0.f, 0.f, "%.3f" );
                    if ( k < 2 ) ImGui::SameLine();
                }
                if ( npts > 1 ) {
                    // Only emit the delete button AND its SameLine when it is
                    // actually drawn: a pending SameLine with no widget would
                    // pull the next point's first cell onto this row.
                    ImGui::SameLine();
                    if ( dangerButton( ICON_XMARK "##ptdel" ) ) remove_idx = pi;
                }
                if ( changed ) {
                    for ( int k = 0; k < 3; ++k ) c.move_points[pi * 3 + k] = pv[k];
                    markDirty();
                }
                ImGui::PopID();
            }
            if ( remove_idx >= 0 ) {
                c.move_points.erase( c.move_points.begin() + remove_idx * 3,
                                     c.move_points.begin() + remove_idx * 3 + 3 );
                markDirty();
            }
            if ( ghostButton( "+ point##mvaddpt" ) ) {
                const float tmax = (float)( ctx.system().t_max > 0.0 ? ctx.system().t_max : 1.0 );
                const float lt = npts ? c.move_points[( npts - 1 ) * 3 + 0] : 0.f;
                const float lx = npts ? c.move_points[( npts - 1 ) * 3 + 1] : c.x;
                const float ly = npts ? c.move_points[( npts - 1 ) * 3 + 2] : c.y;
                c.move_points.push_back( std::min( tmax, lt + 1.f ) );
                c.move_points.push_back( lx );
                c.move_points.push_back( ly );
                markDirty();
            }
        }

        // Trajectory: x(t), y(t) over [0, t_max], plus a Convert-to-custom button.
        if ( c.move_idx != 0 ) {
            ImGui::Checkbox( "Trajectory##mvtog", &p.move_plot_open );
            if ( p.move_plot_open ) {
                const float tmax = (float)( ctx.system().t_max > 0.0 ? ctx.system().t_max : 1.0 );
                const int   NP   = 128;
                std::vector<float> ts( NP ), xs( NP ), ys( NP );
                for ( int k = 0; k < NP; ++k ) {
                    const Type::real tk = tmax * k / float( NP - 1 );
                    Type::real ox = 0, oy = 0;
                    moveOffsetAt( c, tk, ox, oy );
                    ts[k] = (float)tk;
                    xs[k] = (float)( c.x + ox );
                    ys[k] = (float)( c.y + oy );
                }
                if ( ImPlot::BeginPlot( "##mvtplot", ImVec2( -1, 150 ) ) ) {
                    ImPlot::SetupAxes( "t [ps]", "centre [mum]" );
                    ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, (double)tmax, ImGuiCond_Always );
                    ImPlotSpec sx; sx.LineColor = ImVec4( 0.35f, 0.7f, 1.0f, 1.0f );
                    ImPlot::PlotLine( "x(t)", ts.data(), xs.data(), NP, sx );
                    ImPlotSpec sy; sy.LineColor = ImVec4( 1.0f, 0.7f, 0.35f, 1.0f );
                    ImPlot::PlotLine( "y(t)", ts.data(), ys.data(), NP, sy );
                    ImPlot::EndPlot();
                }
                if ( c.move_idx != 5 && ghostButton( "Convert to custom##mvconv" ) ) {
                    const int NS = 6;
                    c.move_points.clear();
                    for ( int k = 0; k < NS; ++k ) {
                        const Type::real tk = tmax * k / float( NS - 1 );
                        Type::real ox = 0, oy = 0;
                        moveOffsetAt( c, tk, ox, oy );
                        c.move_points.push_back( (float)tk );
                        c.move_points.push_back( (float)ox );
                        c.move_points.push_back( (float)oy );
                    }
                    c.move_idx = 5;
                    c.move_path.clear();
                    markDirty();
                }
            }
        }
    };

    auto body_behavior = [&]() {
        if ( beginComponentTable( "##env_behavior" ) ) {
            if ( tableRadioRow( "Polarization", "##envpol", kPolarizationNames, 3, c.polarization_idx ) ) markDirty();
            const bool is_complex_target = ctx.envelopes.validIndex( p.selected_target )
                                           ? ctx.envelopes[p.selected_target].is_complex : true;
            if ( tableRadioRow( "Behavior", "##envbeh", kBehaviorNames, 5, c.behavior_idx,
                                is_complex_target ? 0u : ( 1u << 4 ) ) ) markDirty();
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::TextUnformatted( "Adaptive \xCE\x94t" );
            ImGui::TableSetColumnIndex( 1 );
            static const char* s_ads_names[] = { "none", "auto", "value" };
            ImGui::SetNextItemWidth( 90.f );
            if ( ImGui::Combo( "##ads_mode", &c.ads_idx, s_ads_names, 3 ) ) markDirty();
            attachTooltip( "Pseudo-adaptive \xCE\x94t:\n"
                           "  none  - no effect\n"
                           "  auto  - \xCE\x94t = sigma/10 over the pulse window\n"
                           "  value - use this fixed \xCE\x94t over the pulse window" );
            if ( c.ads_idx == 2 ) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth( 100.f );
                if ( dragOrEditFloat( "##ads_val", &c.ads_value, 0.f, 0.f, 0.f, "%.4f" ) ) markDirty();
            }
            ImGui::EndTable();
        }
    };

    auto body_temporal = [&]() {
        int remove_idx = -1;
        for ( int ti = 0; ti < (int)c.temporals.size(); ti++ ) {
            auto& t = c.temporals[ti];
            ImGui::PushID( ti );
            if ( beginComponentTable( "##env_temporal" ) ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::Text( "Component %d", ti );
                ImGui::TableSetColumnIndex( 1 );
                if ( c.temporals.size() > 1 && dangerButton( ICON_XMARK "##envtdel" ) )
                    remove_idx = ti;
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::TextUnformatted( "Type" );
                ImGui::TableSetColumnIndex( 1 );
                const SegmentItem type_items[] = {
                    { kTemporalNames[0], Theme::accent() }, { kTemporalNames[1], Theme::accent() },
                    { kTemporalNames[2], Theme::accent() }, { kTemporalNames[3], Theme::accent() } };
                if ( segmentedSingle( "##envttype", type_items, 4, t.type_idx ) ) markDirty();
                const bool is_const = ( t.type_idx == 0 );
                {
                    ScopedDisabled lock( is_const );
                    if ( tableFloatRow( "t0",    "##ctmp_t0", t.t0    ) ) markDirty();
                    if ( tableFloatRow( "sigma", "##ctmp_s",  t.sigma ) ) markDirty();
                    if ( tableFloatRow( "freq",  "##ctmp_f",  t.freq  ) ) markDirty();
                }
                ImGui::EndTable();
            }
            ImGui::PopID();
        }
        if ( remove_idx >= 0 )
            c.temporals.erase( c.temporals.begin() + remove_idx );
        if ( accentButton( "Add temporal component##envtadd" ) )
            c.temporals.push_back( TemporalComponentEdit{} );
        attachTooltip( "Several temporal components on one layer are summed on the host\n"
                       "into that layer's single amplitude." );
    };

    // --- collapsible sections: one per component, with per-panel persistence.
    // The sec_* open flags are per panel, so sections keep their open/closed
    // state when the user switches components. A section's body only renders
    // while it is expanded. Phase/Placement/Shape only exist for regular
    // (non-noise) layers.
    auto guiSection = []( const char* label, bool& open, auto&& body ) {
        ImGui::SetNextItemOpen( open, ImGuiCond_Always );
        const bool is_open = ImGui::CollapsingHeader( label );
        if ( is_open != open ) open = is_open;
        if ( is_open ) body();
    };

    if ( !c.is_noise_layer ) {
        guiSection( "Shape", p.sec_shape, body_shape );
        guiSection( "Placement", p.sec_place, body_place );
        guiSection( "Movement", p.sec_movement, body_movement );
        guiSection( "Phase & momentum", p.sec_phase, body_phase );
    } else {
        ImGui::Spacing();
        renderNoiseParams( c.noise, markDirty );
    }

    guiSection( "Behaviour", p.sec_behavior, body_behavior );
    guiSection( "Temporal components", p.sec_temporal, body_temporal );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
