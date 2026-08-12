#ifdef SFML_RENDER

#include "source/gui/sfml/envelope/envelope_editor_window.hpp"

#include <algorithm>
#include <cstdio>
#include "imgui.h"
#include "solver/solver.hpp"
#include "source/gui/sfml/core/dock_layout.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/envelope/envelope_model.hpp"
#include "source/gui/sfml/envelope/envelope_registry.hpp"
#include "source/gui/sfml/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void EnvelopeEditorManager::add( GuiContext& ctx ) {
    const int W  = (int)ctx.solver.system.p.N_c;
    const int H  = (int)ctx.solver.system.p.N_r;
    const int id = next_id_++;

    EnvelopeEditorPanel p;
    p.panel_id      = id;
    p.open          = true;
    p.title         = "Envelope Editor##enved_" + std::to_string( id );
    p.saved_dock_id = ctx.dock.default_dock_id;
    p.preview.init( W, H );

    // Select first available target and load its CLI-defined parameters
    p.selected_target = ctx.envelopes.firstAvailable();
    if ( ctx.envelopes.validIndex( p.selected_target ) ) {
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

void EnvelopeEditorManager::renderAll( GuiContext& ctx ) {
    for ( auto& p : panels ) renderPanel( ctx, p );
}

void EnvelopeEditorManager::renderPanel( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    // Rebuild CPU preview if dirty; live-apply to GPU if enabled
    const bool was_dirty = p.preview_dirty;
    rebuildPreview( ctx, p );
    if ( p.live_apply && was_dirty )
        applyToMatrix( ctx, p, /*push_revision=*/false );

    if ( p.saved_dock_id != 0 )
        ImGui::SetNextWindowDockID( p.saved_dock_id, ImGuiCond_Appearing );
    ImGui::SetNextWindowSize( ImVec2( 900, 620 ), ImGuiCond_FirstUseEver );
    if ( !ImGui::Begin( p.title.c_str(), &p.open ) ) {
        ImGui::End();
        return;
    }
    p.saved_dock_id = ImGui::GetWindowDockID();

    renderLeftColumn( ctx, p );
    ImGui::SameLine();
    renderPreviewColumn( ctx, p );

    ImGui::End();
}

void EnvelopeEditorManager::renderLeftColumn( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    auto& registry = ctx.envelopes;

    const float avail_x = ImGui::GetContentRegionAvail().x;
    const float left_w  = avail_x * 0.38f;

    ImGui::BeginChild( "##enved_left", ImVec2( left_w, 0 ), false );

    // -- Target dropdown --
    {
        ImGui::TextUnformatted( "Target matrix:" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( -1.f );
        const char* preview = ( registry.count() == 0 ) ? "---"
            : registry[p.selected_target].label.c_str();
        if ( ImGui::BeginCombo( "##envtarget", preview ) ) {
            for ( int i = 0; i < registry.count(); i++ ) {
                const auto& d = registry[i];
                if ( !d.available ) {
                    ImGui::BeginDisabled();
                    ImGui::Selectable( d.label.c_str(), false );
                    ImGui::EndDisabled();
                    if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                        ImGui::SetTooltip( "%s", d.unavail_reason.c_str() );
                } else {
                    bool sel = ( p.selected_target == i );
                    if ( ImGui::Selectable( d.label.c_str(), sel ) ) {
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

    // -- Spatial component list --
    {
        ImGui::TextUnformatted( "Spatial components:" );
        const float list_h = 100.f;
        if ( ImGui::BeginListBox( "##complist", ImVec2( -1, list_h ) ) ) {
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
        if ( ImGui::Button( "+ Add" ) ) {
            p.components.emplace_back();
            p.selected_component = (int)p.components.size() - 1;
            p.preview_dirty = true;
        }
        ImGui::SameLine();
        if ( ImGui::Button( "- Remove" ) && p.selected_component >= 0 && p.selected_component < (int)p.components.size() ) {
            p.components.erase( p.components.begin() + p.selected_component );
            p.selected_component = std::min( p.selected_component, (int)p.components.size() - 1 );
            p.preview_dirty = true;
        }
        ImGui::SameLine();
        if ( p.selected_component >= 0 && p.selected_component < (int)p.components.size() ) {
            auto& sc = p.components[p.selected_component];
            if ( ImGui::Button( sc.enabled ? "Disable" : "Enable" ) ) {
                sc.enabled = !sc.enabled;
                p.preview_dirty = true;
            }
        }
    }

    // -- Per-component parameter editor --
    if ( p.selected_component >= 0 && p.selected_component < (int)p.components.size() )
        renderComponentEditor( ctx, p );

    ImGui::Separator();

    // -- Apply button + live apply checkbox --
    {
        const float avail = ImGui::GetContentRegionAvail().x;
        const float btn_w = avail * 0.65f;
        if ( ImGui::Button( "Apply to Matrix", ImVec2( btn_w, 0 ) ) ) {
            applyToMatrix( ctx, p );

            // Record timeline event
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
                        ctx.solver.system.iteration, ctx.solver.system.p.t );
                }
            }
        }
        ImGui::SameLine();
        bool live_apply_before = p.live_apply;
        ImGui::Checkbox( "Live##live_apply", &p.live_apply );
        attachTooltip( "When active, every parameter change is immediately applied to the GPU matrix (no revision saved)." );
        // Warn the user once when they first enable Live Apply
        if ( p.live_apply && !live_apply_before && !p.live_apply_warned )
            ImGui::OpenPopup( "live_apply_warning##lw" );
        if ( ImGui::BeginPopupModal( "live_apply_warning##lw", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
            ImGui::Text( "Live Apply enabled" );
            ImGui::Separator();
            ImGui::TextWrapped( "Every preview rebuild will immediately overwrite the GPU matrix.\n"
                                "This bypasses the revision history and cannot be undone.\n"
                                "Disable Live Apply and click 'Apply to Matrix' for a tracked change." );
            ImGui::Separator();
            if ( ImGui::Button( "OK, continue##lw_ok", ImVec2( 140, 0 ) ) ) {
                p.live_apply_warned = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if ( ImGui::Button( "Cancel##lw_cancel", ImVec2( 100, 0 ) ) ) {
                p.live_apply = false;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }
    if ( !p.last_apply_status.empty() )
        ImGui::TextDisabled( "%s", p.last_apply_status.c_str() );

    // -- Revision history --
    if ( ImGui::CollapsingHeader( "Revisions" ) ) {
        if ( ImGui::BeginListBox( "##revlist", ImVec2( -1, 80 ) ) ) {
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
        if ( !has_sel ) ImGui::BeginDisabled();
        if ( ImGui::Button( "Preview##rev_prev", ImVec2( -1, 0 ) ) && has_sel ) {
            // Load the revision's parameters into the editor and rebuild the preview without
            // applying it to the GPU matrix.  The user can still Restore or discard from there.
            const auto& rev      = p.revisions[p.selected_revision];
            p.components         = rev.components; // temporal is embedded per-component
            p.selected_component = p.components.empty() ? -1 : 0;
            p.preview_dirty      = true;
        }
        if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
            ImGui::SetTooltip( "Load this revision into the editor and rebuild the preview without writing to the GPU" );
        if ( ImGui::Button( "Restore (Apply)##rev", ImVec2( -1, 0 ) ) && has_sel ) {
            const auto& rev      = p.revisions[p.selected_revision];
            p.components         = rev.components; // temporal is embedded per-component
            p.selected_component = p.components.empty() ? -1 : 0;
            p.preview_dirty      = true;
            applyToMatrix( ctx, p, /*push_revision=*/true );
        }
        if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
            ImGui::SetTooltip( "Load this revision and immediately apply it to the GPU matrix" );
        if ( !has_sel ) ImGui::EndDisabled();
    }

    ImGui::EndChild(); // left column
}

void EnvelopeEditorManager::renderComponentEditor( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    auto& c = p.components[p.selected_component];
    ImGui::Separator();
    ImGui::TextUnformatted( "Component parameters:" );

    auto markDirty = [&]() { p.preview_dirty = true; };

    // -- Lock + layer type tabs --
    {
        if ( ImGui::Checkbox( "Lock##complock", &c.locked ) ) markDirty();
        attachTooltip( "Prevent this component from being moved or resized via the preview canvas." );
        ImGui::SameLine();
        ImGui::Spacing(); ImGui::SameLine();

        int layer_type = c.is_noise_layer ? 1 : 0;
        static const char* layer_type_names[] = { "Regular", "Noise" };
        if ( radioRow( layer_type_names, 2, layer_type ) ) {
            c.is_noise_layer = ( layer_type == 1 );
            if ( c.is_noise_layer ) c.noise.enabled = true;
            markDirty();
        }
    }

    if ( c.locked ) ImGui::BeginDisabled();

    // ---- Regular layer parameters (hidden for noise layers) ----
    if ( !c.is_noise_layer ) {
        ImGui::Spacing();
        if ( labeledFloat( "Amplitude", "##amp",  c.amp      ) ) markDirty();
        if ( labeledFloat( "Width X",   "##wx",   c.width_x  ) ) markDirty();
        if ( labeledFloat( "Width Y",   "##wy",   c.width_y  ) ) markDirty();
        if ( labeledFloat( "Center X",  "##cx",   c.x        ) ) markDirty();
        if ( labeledFloat( "Center Y",  "##cy",   c.y        ) ) markDirty();
        if ( labeledFloat( "Exponent",  "##exp",  c.exponent ) ) markDirty();
        if ( labeledFloat( "k0_x",      "##k0x",  c.k0_x     ) ) markDirty();
        if ( labeledFloat( "k0_y",      "##k0y",  c.k0_y     ) ) markDirty();
        if ( labeledInt(   "Charge m",  "##m",    c.m        ) ) markDirty();

        ImGui::Spacing();
        ImGui::TextUnformatted( "Type flags:" );
        if ( ImGui::Checkbox( "Gauss##fg",    &c.flag_gauss    ) ) markDirty();  ImGui::SameLine();
        if ( ImGui::Checkbox( "Ring##fr",     &c.flag_ring     ) ) markDirty();  ImGui::SameLine();
        if ( ImGui::Checkbox( "NoDivide##fn", &c.flag_noDivide ) ) markDirty();
        if ( ImGui::Checkbox( "OuterExp##fo", &c.flag_outerExp ) ) markDirty();  ImGui::SameLine();
        if ( ImGui::Checkbox( "Local##fl",    &c.flag_local    ) ) markDirty();
    }

    // ---- Noise layer parameters (hidden for regular layers) ----
    if ( c.is_noise_layer ) {
        ImGui::Spacing();
        if ( ImGui::DragFloat( "Amplitude##noiseamp", &c.noise.amplitude, 1e-4f, 0.f, 1e9f, "%.3e" ) ) markDirty();
        attachTooltip( "Uniform: max absolute value; Gaussian/Correlated: std-dev." );

        static const char* noise_type_names[] = { "Uniform", "Gaussian", "Correlated" };
        ImGui::SetNextItemWidth( 120.f );
        if ( ImGui::Combo( "Type##cntype", &c.noise.type_idx, noise_type_names, 3 ) ) markDirty();
        if ( c.noise.type_idx == 2 ) {
            ImGui::SetNextItemWidth( 140.f );
            if ( ImGui::DragFloat( "Corr.##cncorr", &c.noise.correlation_length, 0.01f, 0.f, 1000.f, "%.2f" ) ) markDirty();
            attachTooltip( "Spatial correlation length (same units as L_x / L_y)." );
        }
        ImGui::SetNextItemWidth( 100.f );
        if ( ImGui::InputInt( "Seed##cnseed", &c.noise.seed ) ) {
            if ( c.noise.seed < 0 ) c.noise.seed = 0;
            c.noise.last_used_seed = 0;
            markDirty();
        }
        attachTooltip( "0 = new random seed each preview rebuild." );
        ImGui::SameLine();
        if ( ImGui::Button( "Re-roll##cnreroll" ) ) { c.noise.last_used_seed = 0; markDirty(); }
        if ( c.noise.last_used_seed != 0 )
            ImGui::TextDisabled( "seed: %u", c.noise.last_used_seed );
    }

    // ---- Common: Polarization, Behavior, Adaptive dt ----
    ImGui::Spacing();
    ImGui::Separator();

    ImGui::TextUnformatted( "Polarization:" );
    if ( radioRow( kPolarizationNames, 3, c.polarization_idx ) ) markDirty();

    ImGui::TextUnformatted( "Behavior:" );
    const bool is_complex_target = ctx.envelopes.validIndex( p.selected_target )
                                   ? ctx.envelopes[p.selected_target].is_complex : true;
    if ( radioRow( kBehaviorNames, 5, c.behavior_idx, is_complex_target ? 0u : ( 1u << 4 ) ) ) markDirty();

    ImGui::TextUnformatted( "Adaptive dt (ads):" );
    static const char* s_ads_names[] = { "none", "auto", "value" };
    ImGui::SetNextItemWidth( 90.f );
    if ( ImGui::Combo( "##ads_mode", &c.ads_idx, s_ads_names, 3 ) ) markDirty();
    attachTooltip( "Pseudo-adaptive dt:\n"
                   "  none  - no effect\n"
                   "  auto  - dt = sigma/10 over the pulse window\n"
                   "  value - use this fixed dt over the pulse window" );
    if ( c.ads_idx == 2 ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 100.f );
        if ( ImGui::InputFloat( "##ads_val", &c.ads_value, 0.f, 0.f, "%.4f" ) ) markDirty();
    }

    // -- Noise overlay for regular layers --
    if ( !c.is_noise_layer ) {
        ImGui::Spacing();
        ImGui::Separator();
        if ( ImGui::Checkbox( "Add noise##cnoise", &c.noise.enabled ) ) markDirty();
        attachTooltip( "Add noise on top of this envelope component." );
        if ( c.noise.enabled ) {
            static const char* onoise_type_names[] = { "Uniform", "Gaussian", "Correlated" };
            ImGui::SetNextItemWidth( 120.f );
            if ( ImGui::Combo( "Overlay type##ontype", &c.noise.type_idx, onoise_type_names, 3 ) ) markDirty();
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 100.f );
            if ( ImGui::DragFloat( "Amp##onamp", &c.noise.amplitude, 1e-4f, 0.f, 1e9f, "%.3e" ) ) markDirty();
            if ( c.noise.type_idx == 2 ) {
                ImGui::SetNextItemWidth( 140.f );
                if ( ImGui::DragFloat( "Corr.##oncorr", &c.noise.correlation_length, 0.01f, 0.f, 1000.f, "%.2f" ) ) markDirty();
                attachTooltip( "Spatial correlation length (same units as L_x / L_y)." );
            }
            ImGui::SetNextItemWidth( 100.f );
            if ( ImGui::InputInt( "Seed##onseed", &c.noise.seed ) ) {
                if ( c.noise.seed < 0 ) c.noise.seed = 0;
                c.noise.last_used_seed = 0;
                markDirty();
            }
            attachTooltip( "0 = new random seed each preview rebuild." );
            ImGui::SameLine();
            if ( ImGui::Button( "Re-roll##onreroll" ) ) { c.noise.last_used_seed = 0; markDirty(); }
        }
    }

    // -- Temporal section (per component) --
    ImGui::Spacing();
    ImGui::Separator();
    if ( ImGui::CollapsingHeader( "Temporal##ctmp" ) ) {
        auto& t = c.temporal;
        ImGui::TextUnformatted( "Type:" );
        if ( radioRow( kTemporalNames, 4, t.type_idx ) ) markDirty();
        const bool is_const = ( t.type_idx == 0 );
        if ( is_const ) ImGui::BeginDisabled();
        if ( labeledFloat( "t0",    "##ctmp_t0", t.t0    ) ) markDirty();
        if ( labeledFloat( "sigma", "##ctmp_s",  t.sigma ) ) markDirty();
        if ( labeledFloat( "freq",  "##ctmp_f",  t.freq  ) ) markDirty();
        if ( is_const ) ImGui::EndDisabled();
    }

    if ( c.locked ) ImGui::EndDisabled();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
