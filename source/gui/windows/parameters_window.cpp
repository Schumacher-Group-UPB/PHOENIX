#ifdef SFML_RENDER

#include "gui/windows/parameters_window.hpp"

#include <algorithm>
#include <cstring>
#include <variant>
#include "imgui.h"
#include "imspinner.h"
#include "compute/device.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"
#include "backend/backend.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/mini_plot.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {
namespace {

// Soft warning-tinted frame marking a staged (not-yet-applied) parameter value.
ImVec4 stagedColor() { return Theme::withAlpha( Theme::warning(), 0.35f ); }

// History-matrix keys live in their own window (History Matrix); the Parameters
// window must skip them or they would be edited in two places at once.
bool isHistoryKey( const char* cli_key ) {
    static const char* kKeys[] = {
        "--historyMatrix", "--historyStartTime", "--historyEndTime",
        "--historySubsample", "--historyStartX", "--historyStartY",
        "--historyEndX", "--historyEndY",
    };
    if ( !cli_key ) return false;
    for ( const char* k : kKeys )
        if ( std::strcmp( cli_key, k ) == 0 ) return true;
    return false;
}

// Cadence magnitude/unit sub-descriptors are edited by the combined picker in
// the Control window (value + unit), so skip them here to avoid two editors.
bool isCadenceKey( const char* cli_key ) {
    static const char* kKeys[] = {
        "--outputCadence", "--outputCadenceUnit", "--fftCadence", "--fftCadenceUnit",
    };
    if ( !cli_key ) return false;
    for ( const char* k : kKeys )
        if ( std::strcmp( cli_key, k ) == 0 ) return true;
    return false;
}
} // namespace

std::string ParametersWindow::keyOf( const ParameterDescriptor& d ) {
    if ( d.cli_key ) return std::string( d.cli_key );
    return d.display_name ? std::string( d.display_name ) : std::string();
}

void ParametersWindow::captureDefaults( SystemParameters& sys ) {
    saved_defaults_.clear();
    for ( const auto& d : ParameterRegistry::all() )
        if ( d.runtime_updatable && d.get )
            saved_defaults_.emplace( d.display_name, d.get( sys ) );
}

const ParamValue* ParametersWindow::stagedValue( const ParameterDescriptor& d ) const {
    if ( live_apply_ ) return nullptr;
    const auto it = pending_.find( keyOf( d ) );
    return it == pending_.end() ? nullptr : &it->second;
}

void ParametersWindow::renderParamLabel( const ParameterDescriptor& d, float label_col ) {
    ImGui::TableSetColumnIndex( 0 );
    ImGui::AlignTextToFramePadding();
    const char* full = d.display_name ? d.display_name : "";
    const bool  truncated = ImGui::CalcTextSize( full ).x > label_col;
    if ( !truncated ) {
        ImGui::TextUnformatted( full );
    } else {
        std::string s = full;
        const float ell_w = ImGui::CalcTextSize( "\xe2\x80\xa6" ).x;
        while ( !s.empty() && ImGui::CalcTextSize( s.c_str() ).x + ell_w > label_col )
            s.pop_back();
        s += "\xe2\x80\xa6";
        ImGui::TextUnformatted( s.c_str() );
    }
    if ( !ImGui::IsItemHovered() ) return;
    if ( truncated && d.tooltip ) ImGui::SetTooltip( "%s\n%s", full, d.tooltip );
    else if ( truncated )         ImGui::SetTooltip( "%s", full );
    else if ( d.tooltip )         ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderLiveApplyHeader( GuiContext& ctx ) {
    constexpr float kSpinR  = 7.f;
    const float     spacing = ImGui::GetStyle().ItemSpacing.x;
    const float     frame_h = ImGui::GetFrameHeight();
    const ImVec2    row     = ImGui::GetCursorScreenPos();
    const bool      on      = live_apply_;

    // Spinner slot at the head of the row, positioned explicitly so the switch
    // anchors to the row's top-left rather than the spinner's line box.
    spinner_nextdot_ -= on ? 0.07f : 0.010f;
    const ImColor spin_col = on ? ImColor( Theme::success() )
                                : ImColor( Theme::withAlpha( Theme::textDim(), 0.85f ) );
    ImGui::SetCursorScreenPos(
        ImVec2( row.x, row.y + frame_h * 0.5f - kSpinR - ImGui::GetStyle().FramePadding.y ) );
    ImSpinner::SpinnerDots( "##live_apply_spin", &spinner_nextdot_, kSpinR, 2.f, spin_col,
                            on ? 2.0f : 0.35f, 8 );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( on ? "Live Apply is on: edits apply immediately"
                              : "Live Apply is off: edits are staged" );
    ImGui::SetCursorScreenPos( ImVec2( row.x + 2.f * kSpinR + spacing, row.y ) );

    // Row 1: the mode switch, with a subtitle explaining what it does now.
    const bool changed = switchControlTitled(
        "##live_apply", live_apply_, "Live Apply",
        on ? "Edits apply to the running solver immediately"
           : "Edits are staged until you press Apply Now",
        "When on, parameter edits are applied to the running solver immediately.\n"
        "When off, edits are staged (soft yellow) until you press Apply Now." );
    // Turning Live Apply on flushes anything staged while it was off.
    if ( changed && live_apply_ ) applyPending( ctx );

    // Row 2: the batch action + how much is staged.
    ImGui::Spacing();
    const bool has_pending = !pending_.empty();
    {
        ScopedDisabled lock( !has_pending );
        if ( accentButton( "Apply Now" ) ) applyPending( ctx );
    }
    attachTooltip( "Apply every staged parameter change at once." );

    if ( has_pending ) {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored( Theme::warning(), "%d staged", (int)pending_.size() );
    }
}

void ParametersWindow::proposeParameter( GuiContext& ctx, const ParameterDescriptor& d,
                                         const ParamValue& v, bool coalesce ) {
    if ( live_apply_ ) {
        commitParameter( ctx, d, v, coalesce );
        return;
    }
    pending_[keyOf( d )] = v;
}

void ParametersWindow::commitParameter( GuiContext& ctx, const ParameterDescriptor& d,
                                        const ParamValue& v, bool coalesce ) {
    auto&                    sys      = ctx.system();
    const ParamEditContext   edit_ctx = ctx.paramEditContext();

    // Mid-run a restart-required value can never be applied: say so instead of
    // pretending (same protocol as before, now collected so Apply Now can raise
    // one prompt for several entries).
    if ( d.requires_restart && edit_ctx == ParamEditContext::Running ) {
        const std::string name = d.display_name ? d.display_name : keyOf( d );
        pending_restart_list_.push_back( name + " (" + paramValueToString( v ) + ")" );
        return;
    }
    // Pre-launch there is nothing to restart and nothing to pause; the value is
    // simply what the next launch is built from.
    if ( edit_ctx == ParamEditContext::Setup ) {
        if ( d.set ) d.set( sys, v );
        return;
    }

    ScopedSolverPause pause( ctx.solver_ctl );

    // Switching the RNG engine also rebuilds the device RNG from the current seed.
    if ( d.cli_key && std::strcmp( d.cli_key, "--rngEngine" ) == 0 ) {
        const std::string chosen = std::get<std::string>( v );
        if ( ctx.hasSolver() ) ctx.solver().setRngEngine( chosen );
        else if ( d.set )      d.set( sys, v );
        ctx.solver_ctl.markParametersDirty();
        ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, chosen,
                                      sys.iteration, sys.p.t );
        return;
    }
    const bool noise_was_active = sys.evaluateStochastic();
    if ( d.set ) d.set( sys, v );
    // Debounced: rapid edits / slider drags coalesce into a single re-bake +
    // recompile + graph re-capture.
    ctx.solver_ctl.markParametersDirtyDebounced();
    // The seed lives in SystemParameters and has just been set; re-seeding the
    // device RNG is only meaningful when one exists. Without a solver the new
    // seed is simply picked up when the RNG is first created.
    if ( d.cli_key && std::strcmp( d.cli_key, "--seed" ) == 0 && ctx.hasSolver() )
        ctx.solver().reseedRandomNumberGenerator( sys.random_seed );
    // Turning the noise off (e.g. a regen field's `scale` parameter set to 0)
    // must also clear the RNG noise buffer, or the last generated noise field
    // stays in the matrix a later re-enable would read.
    if ( noise_was_active && !sys.evaluateStochastic() && ctx.hasSolver() )
        ctx.solver().clearRandomNumberBuffer();
    // A guard-affecting edit (e.g. raising `stochastic_amplitude`) must
    // re-evaluate the guard map and materialize any matrix it just activated,
    // or the kernels keep compiling the feature out. The reconcile may have
    // reallocated device storage, so rebuild the GUI registries in lockstep.
    if ( ctx.hasSolver() && ctx.solver().refreshGuardsAndReconcile() ) {
        ctx.matrices.build( ctx.solver() );
        ctx.envelopes.build( ctx.solver() );
    }
    if ( coalesce )
        ctx.timeline_recorder.beginOrContinueGesture( EventCategory::Parameter, d.cli_key,
                                                      paramValueToString( v ), sys.iteration, sys.p.t );
    else
        ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, paramValueToString( v ),
                                      sys.iteration, sys.p.t );
}

void ParametersWindow::applyPending( GuiContext& ctx ) {
    if ( pending_.empty() ) return;
    // Walk the registry (stable order) rather than the map, so the apply order
    // does not depend on hash ordering.
    for ( const auto& d : ParameterRegistry::all() ) {
        const auto it = pending_.find( keyOf( d ) );
        if ( it == pending_.end() ) continue;
        if ( d.set ) commitParameter( ctx, d, it->second );
    }
    pending_.clear();
}

namespace {
// The unit a parameter's value is expressed in: the active system's base unit
// for its dimension (general/CLI keys) or the declared `& unit` (system params).
std::string unitLabelFor( const ParameterDescriptor& d, const SystemParameters& sys ) {
    if ( d.unit_dim >= 0 && sys.unitsReady() )
        return sys.units().baseName( (Units::Dim)d.unit_dim );
    if ( d.unit && *d.unit ) return d.unit;
    return {};
}
} // namespace

void ParametersWindow::renderUnitEditor( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();
    if ( !sys.unitsReady() || !d.set || !d.get ) return;
    const std::string label = unitLabelFor( d, sys );
    if ( label.empty() ) return;

    const ParamValue live = d.get( sys );
    if ( !std::holds_alternative<Type::real>( live ) ) return;

    const std::string key = keyOf( d );
    const std::string id  = "##unitedit_" + key;

    std::string text;
    const auto  it = unit_text_.find( key );
    if ( it != unit_text_.end() ) text = it->second;
    else text = formatScientific( (double)std::get<Type::real>( live ) );

    char buf[128];
    std::strncpy( buf, text.c_str(), sizeof( buf ) - 1 );
    buf[sizeof( buf ) - 1] = '\0';

    ImGui::PushID( id.c_str() );
    ImGui::SetNextItemWidth( -1.f );
    const std::string hint = "type e.g. 1" + label;
    if ( ImGui::InputTextWithHint( "##unitval", hint.c_str(), buf, sizeof( buf ),
                                   ImGuiInputTextFlags_EnterReturnsTrue ) ) {
        unit_text_[key] = buf;
        try {
            const Type::real v = sys.parseQuantityIn( buf, label, key );
            unit_result_[key] = "= " + formatScientific( (double)v ) + " " + label;
            proposeParameter( ctx, d, ParamValue{ v }, /*coalesce=*/false );
        } catch ( const std::exception& ex ) {
            unit_result_[key] = std::string( "invalid: " ) + ex.what();
        }
    }
    const auto rit = unit_result_.find( key );
    if ( rit != unit_result_.end() ) ImGui::TextDisabled( "%s", rit->second.c_str() );
    else ImGui::TextDisabled( "in %s", label.c_str() );
    ImGui::PopID();
}

void ParametersWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys = ctx.system();

    ImGui::SetNextWindowSize( ImVec2( 460, 680 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowSizeConstraints( ImVec2( 380, 240 ), ImVec2( 10000, 10000 ) );
    beginWindow( ctx, "Parameters", &open );

    // "Revert to Default" restores the values captured the first time the window
    // opened (i.e. the CLI defaults — they are baked in, not persisted).
    if ( saved_defaults_.empty() )
        captureDefaults( sys );

    // In Setup mode the run does not exist yet, so "can this be applied to a
    // live solver?" is the wrong question — the only one that matters is whether
    // the registry can write it at all. See editableIn() in parameter_registry.hpp.
    const ParamEditContext edit_ctx = ctx.paramEditContext();

    // Editing mode card: Live Apply switch + the batch Apply Now action.
    //
    // Pinned ABOVE the scrolling body. Both controls apply to changes made
    // further down the list, so a long parameter list must never be able to
    // scroll them out of reach.
    sectionCardBegin( "##edit_card" );
    renderLiveApplyHeader( ctx );
    sectionCardEnd();

    // Every category card and the defaults card live in this child; it takes
    // the remaining height and owns the scrollbar, so the header above stays
    // fixed while the list scrolls under it.
    ImGui::BeginChild( "##params_body", ImVec2( 0, 0 ), ImGuiChildFlags_None );

    // Group the visible rows by category first, so each section's table can size
    // its label column to the rows it will actually draw.
    struct Group {
        ParamCategory                    cat;
        std::vector<const ParameterDescriptor*> rows;
    };
    std::vector<Group> groups;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !editableIn( d, edit_ctx ) ) continue;
        if ( d.cpu_only ) continue;
        // Launch directives (-start) say how the process was started, not what
        // to simulate; they must never surface as editable rows.
        if ( d.launch_directive ) continue;
        if ( isHistoryKey( d.cli_key ) ) continue;
        if ( isCadenceKey( d.cli_key ) ) continue;
        // Adaptive-dependent fields only make sense while adaptive stepping is on.
        if ( !sys.use_adaptive_timestep &&
             ( std::strcmp( d.cli_key, "--rkvdt" ) == 0 || std::strcmp( d.cli_key, "--tol" ) == 0 ) )
            continue;

        if ( groups.empty() || groups.back().cat != d.category )
            groups.push_back( { d.category, {} } );
        groups.back().rows.push_back( &d );
    }

    bool        any_invalid = false;
    const float char_w      = ImGui::CalcTextSize( "M" ).x;

    for ( auto& g : groups ) {
        const std::string title = categoryTitle( g.cat );
        const int         ci    = static_cast<int>( g.cat );

        sectionCardBegin( ( std::string( "##cat_" ) + title ).c_str() );
        const SectionHeaderResult hdr = collapsibleSection(
            ( std::string( "cat" ) + title ).c_str(), title.c_str(), category_open_[ci] );
        category_open_[ci] = hdr.open;
        if ( !hdr.open ) {
            sectionCardEnd();
            continue;
        }

        // Fixed label column: the average label width plus a few characters
        // (your "average length + a few" rule), clamped so one long name cannot
        // widen the whole section. Longer names are truncated with an ellipsis.
        float sum = 0.f;
        for ( const auto* d : g.rows )
            sum += ImGui::CalcTextSize( d->display_name ? d->display_name : "" ).x;
        const float avg       = g.rows.empty() ? 0.f : sum / (float)g.rows.size();
        const float label_col = std::clamp( avg + 4.f * char_w, 8.f * char_w, 22.f * char_w );

        const std::string     tid    = std::string( "##ptbl_" ) + title;
        const ImGuiTableFlags tflags = ImGuiTableFlags_SizingFixedFit |
                                       ImGuiTableFlags_NoPadOuterX |
                                       ImGuiTableFlags_BordersInnerH;
        if ( ImGui::BeginTable( tid.c_str(), 3, tflags ) ) {
            ImGui::TableSetupColumn( "label", ImGuiTableColumnFlags_WidthFixed, label_col );
            ImGui::TableSetupColumn( "editor", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableSetupColumn( "reset", ImGuiTableColumnFlags_WidthFixed,
                                     ImGui::GetFrameHeight() );

            for ( const auto* d : g.rows ) {
                const std::string key       = keyOf( *d );
                const ParamValue* staged    = stagedValue( *d );
                const bool        is_staged = staged != nullptr;
                const char*       ck        = d->cli_key ? d->cli_key : "";

                ImGui::TableNextRow();
                renderParamLabel( *d, label_col );

                ImGui::TableSetColumnIndex( 1 );

                if ( std::strcmp( ck, "--gpu" ) == 0 ) {
                    if ( is_staged ) ImGui::PushStyleColor( ImGuiCol_FrameBg, stagedColor() );
                    renderDeviceCombo( ctx, *d );
                    if ( is_staged ) ImGui::PopStyleColor();
                } else if ( std::strcmp( ck, "--backend" ) == 0 ) {
                    if ( is_staged ) ImGui::PushStyleColor( ImGuiCol_FrameBg, stagedColor() );
                    renderBackendCombo( ctx, *d );
                    if ( is_staged ) ImGui::PopStyleColor();
                } else if ( std::strcmp( ck, "--rngEngine" ) == 0 ) {
                    if ( is_staged ) ImGui::PushStyleColor( ImGuiCol_FrameBg, stagedColor() );
                    renderRngEngineCombo( ctx, *d );
                    if ( is_staged ) ImGui::PopStyleColor();
                } else if ( std::strcmp( ck, "--noiseType" ) == 0 ) {
                    {
                        ScopedDisabled lock( !sys.evaluateStochastic() );
                        if ( is_staged ) ImGui::PushStyleColor( ImGuiCol_FrameBg, stagedColor() );
                        renderNoiseTypeCombo( ctx, *d );
                        if ( is_staged ) ImGui::PopStyleColor();
                    }
                } else if ( std::strcmp( ck, "--dt-adaptive" ) == 0 ) {
                    renderDtScheduleEditor( ctx, *d );
                } else {
                    // The seed only matters while noise is active (or the initial
                    // state is random); the perlin correlation length only matters
                    // while perlin noise is selected; the amplitude only once the
                    // Imaginary Time checkbox is on.
                    const bool noise_active = sys.evaluateStochastic();
                    const bool seed_disabled = std::strcmp( ck, "--seed" ) == 0 &&
                                               !noise_active && !sys.randomly_initialize_system;
                    const bool corr_disabled = std::strcmp( ck, "--noiseCorrLength" ) == 0 &&
                                               ( !noise_active || sys.noise_type != "perlin" );
                    const bool imag_disabled = std::strcmp( ck, "--imagTime" ) == 0 &&
                                               !sys.use_imaginary_time;

                    bool                      invalid = false;
                    std::optional<ParamValue> newval;
                    bool                      item_active = false;
                    bool                      item_deact  = false;
                    {
                        ScopedDisabled lock( seed_disabled || corr_disabled || imag_disabled );
                        if ( is_staged ) ImGui::PushStyleColor( ImGuiCol_FrameBg, stagedColor() );
                        newval = editParameterValue( *d, sys, invalid, staged, &item_active, &item_deact );
                        if ( is_staged ) ImGui::PopStyleColor();
                    }

                    if ( newval ) proposeParameter( ctx, *d, *newval, item_active || item_deact );
                    else if ( invalid ) any_invalid = true;

                    // The widget is no longer held → any continuous-edit gesture
                    // is complete, so the next drag starts a fresh timeline event.
                    if ( !item_active ) ctx.timeline_recorder.endGesture( key );

                    // Unit-aware sub-editor (value + optional unit suffix) for real
                    // parameters: lets the user type e.g. `1mm` and see the scaled
                    // base-unit value. Shown only when the system defines units.
                    if ( d->type == ParamType::Real ) renderUnitEditor( ctx, *d );
                }

                // Per-row reset: only while a change is staged.
                ImGui::TableSetColumnIndex( 2 );
                if ( is_staged ) {
                    ImGui::PushID( key.c_str() );
                    if ( ghostButton( "\xe2\x86\xba##stagedrevert" ) ) pending_.erase( key );
                    if ( ImGui::IsItemHovered() )
                        ImGui::SetTooltip( "Revert this staged change to the applied value" );
                    ImGui::PopID();
                }
            }
            ImGui::EndTable();
        }
        sectionCardEnd();
    }

    // Defaults & actions card.
    sectionCardBegin( "##defaults_card" );
    if ( any_invalid )
        ImGui::TextColored( Theme::danger(),
                            "Invalid value \xe2\x80\x94 correct it to apply." );

    if ( ghostButton( "Save as Default" ) )
        captureDefaults( sys );
    ImGui::SameLine();
    if ( ghostButton( "Revert to Default" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.runtime_updatable || d.requires_restart || !d.set ) continue;
            const auto it = saved_defaults_.find( d.display_name );
            if ( it != saved_defaults_.end() ) d.set( sys, it->second );
        }
        ctx.solver_ctl.markParametersDirty();
        pending_.clear();         // drop anything staged against the old baseline
        // Restoring defaults can flip a guard too (e.g. stochastic amplitude
        // back to 0, or off a non-zero default) — reconcile like any live edit.
        if ( ctx.hasSolver() && ctx.solver().refreshGuardsAndReconcile() ) {
            ctx.matrices.build( ctx.solver() );
            ctx.envelopes.build( ctx.solver() );
        }
    }
    sectionCardEnd();

    ImGui::EndChild();

    renderRestartPopup();

    endWindow();
}

void ParametersWindow::renderBackendCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const std::string cur    = staged ? std::get<std::string>( *staged ) : sys.backend;

    // Compile-time-activated backends, straight from BackendRegistry::all() --
    // so a build with -DPHOENIX_BACKEND_VULKAN=ON lists Vulkan here with no GUI
    // change at all. Any change requires a restart (matching --solver/--gpu).
    const auto&              backends = BackendRegistry::all();
    std::vector<std::string> labels;
    for ( const auto& b : backends )
        labels.push_back( std::string( b.name ) + " (" + BackendRegistry::precisionString( b ) + ")" );
    std::vector<const char*> items;
    for ( auto& s : labels ) items.push_back( s.c_str() );

    int sel = 0;
    for ( int i = 0; i < (int)backends.size(); ++i )
        if ( backends[i].name == cur ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, items.data(), (int)items.size() ) ) {
        if ( sel >= 0 && backends[sel].name != cur )
            proposeParameter( ctx, d, ParamValue{ std::string( backends[sel].name ) } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderRngEngineCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const std::string cur    = staged ? std::get<std::string>( *staged ) : sys.rng_engine;

    // Whatever the ACTIVE backend can actually build — so Vulkan does not offer
    // curand, which it has no way to construct. Same list the --rngEngine
    // validator uses, so the GUI cannot present a choice the CLI would reject.
    const auto& engines = BackendRegistry::rngEnginesFor( sys.backend );
    const int   n       = (int)engines.size();
    int         sel     = 0;
    for ( int i = 0; i < n; ++i )
        if ( cur == engines[i] ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, engines.data(), n ) ) {
        const std::string chosen = engines[sel];
        if ( chosen != cur )
            proposeParameter( ctx, d, ParamValue{ chosen } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderNoiseTypeCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const std::string cur    = staged ? std::get<std::string>( *staged ) : sys.noise_type;

    static const char* values[] = { "gauss", "random", "perlin" };
    const int          n        = (int)( sizeof( values ) / sizeof( values[0] ) );
    int                sel      = 0;
    for ( int i = 0; i < n; ++i )
        if ( cur == values[i] ) { sel = i; break; }

    const SegmentItem items[] = { { "Gauss", Theme::accent() },
                                  { "Random", Theme::accent() },
                                  { "Perlin", Theme::accent() } };
    if ( segmentedSingle( "##noise", items, n, sel ) ) {
        const std::string chosen = values[sel];
        if ( chosen != cur )
            proposeParameter( ctx, d, ParamValue{ chosen } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderDeviceCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const int         cur    = staged ? std::get<int>( *staged ) : sys.cuda_device;

    // The SELECTED backend's devices, not CUDA's. Under --backend vulkan this
    // lists what the Vulkan loader sees, which may be a different set and a
    // different order than CUDA's.
    const int n = Compute::Device::count( sys.backend );

    ImGui::SetNextItemWidth( -1.f );
    if ( n <= 0 ) {
        ScopedDisabled lock( true );
        ImGui::TextUnformatted( ( "No " + sys.backend + " devices" ).c_str() );
        return;
    }

    std::vector<std::string> labels;
    for ( int i = 0; i < n; ++i )
        labels.push_back( std::to_string( i ) + " - " + Compute::Device::info( sys.backend, i ).name );
    std::vector<const char*> names;
    for ( auto& s : labels ) names.push_back( s.c_str() );

    int sel = ( cur >= 0 && cur < n ) ? cur : 0;
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, names.data(), (int)names.size() ) ) {
        if ( sel != cur )
            proposeParameter( ctx, d, ParamValue{ sel } );
    }
    if ( sel >= 0 && sel < n && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", Compute::Device::info( sys.backend, sel ).description.c_str() );
}

void ParametersWindow::renderDtScheduleEditor( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    // The dedicated dt Schedule window owns the editing buffer; here we only
    // summarise the live value and offer a way in. Decode fresh every frame so
    // the summary tracks edits made in that window.
    std::vector<std::pair<Type::real, Type::real>> sched;
    if ( d.get ) {
        const ParamValue cur = d.get( sys );
        if ( const auto* s = std::get_if<std::string>( &cur ) )
            sched = decodeDtSchedule( *s );
    }

    if ( sched.empty() ) {
        ImGui::TextDisabled( "no triggers" );
    } else {
        Type::real dt_lo = sched.front().second, dt_hi = sched.front().second;
        for ( const auto& e : sched ) {
            dt_lo = std::min( dt_lo, e.second );
            dt_hi = std::max( dt_hi, e.second );
        }
        ImGui::TextDisabled( "%zu point%s  \xc2\xb7  \xCE\x94t %.4g .. %.4g ps", sched.size(),
                             sched.size() == 1 ? "" : "s", (double)dt_lo, (double)dt_hi );
    }

    ImGui::SameLine();
    if ( accentButton( "Edit Schedule...##dtsched_open" ) )
        ctx.windows.dt_schedule.open = true;
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Open the \xCE\x94t Schedule window: a timeline of trigger time -> \xCE\x94t,\n"
                           "with draggable handles. Edits apply from the next trigger time\n"
                           ">= the current t (the solver cursor is monotonic)." );

    // Compact dt-profile sparkline (in schedule order, x = point index).
    if ( sched.size() >= 2 ) {
        std::vector<float> ys;
        ys.reserve( sched.size() );
        for ( const auto& e : sched ) ys.push_back( (float)e.second );

        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const float  w  = std::min( ImGui::GetContentRegionAvail().x, 260.f );
        const float  h  = 22.f;
        drawMiniHistPlot( ImGui::GetWindowDrawList(), p0, ImVec2( p0.x + w, p0.y + h ),
                          ys.data(), (int)ys.size(),
                          ImGui::GetColorU32( Theme::withAlpha( Theme::accent(), 0.9f ) ),
                          nullptr );
        ImGui::Dummy( ImVec2( w, h ) );
    }
}

void ParametersWindow::renderRestartPopup() {
    if ( !pending_restart_list_.empty() ) {
        std::string joined;
        for ( size_t i = 0; i < pending_restart_list_.size(); ++i )
            joined += ( i ? ", " : "" ) + pending_restart_list_[i];
        restart_msg_ = joined;
        pending_restart_list_.clear();
        ImGui::OpenPopup( "Requires Restart##params" );
    }
    renderMessageBox( "Requires Restart##params",
                      ( restart_msg_ + " cannot be changed during a running simulation.\n"
                        "Restart PHOENIX with the matching CLI argument to apply it." ).c_str() );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
