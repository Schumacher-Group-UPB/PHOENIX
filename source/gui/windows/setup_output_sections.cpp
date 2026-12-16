/**
 * @file setup_output_sections.cpp
 * @brief Setup window Configure tab sections: the file-output phase rows and the random initial state rows.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"

#include "system/cli_clause_helpers.hpp"
#include "system/output_plan.hpp"
#include "system/parameter_registry.hpp"
#include "system/system_parameters.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Gui::setup_form;

namespace {

/**
 * @brief Cadence a newly enabled `interval` or `matrices` phase starts from, as the CLI parser chooses it.
 * @param[in] sys [const SystemParameters&] Parameters supplying the end time.
 * @return [Cadence] `t_max / 50` ps (at least 0.01 ps), landing exactly on each output time.
 */
Cadence defaultPhaseCadence( const SystemParameters& sys ) {
    Cadence c{ (Type::real)std::max( 0.01, (double)sys.t_max / 50.0 ), CadenceUnit::Picoseconds, true };
    c.exact = true;
    return c;
}

/**
 * @brief Draws the default / on / never selector of one output phase and applies the choice.
 * @param[in] label [const char*] Row label.
 * @param[in] desc [const char*] Tooltip description.
 * @param[in] state [RowState] Row state.
 * @param[in,out] rule [OutputRule&] Phase rule; `configured` and `enabled` are edited.
 * @return [bool] true when the state changed.
 */
bool phaseStateRow( const char* label, const char* desc, RowState state, OutputRule& rule ) {
    static const char* const kStates[] = { "default", "on", "never" };
    int sel = !rule.configured ? 0 : ( rule.enabled ? 1 : 2 );
    RowOpts o;
    o.state = state;
    o.desc  = desc;
    o.span  = true;
    const bool changed = propertyRow( label, o, [&]( float w ) { return choice( "##state", kStates, 3, sel, w ); } );
    if ( changed ) {
        rule.configured = ( sel != 0 );
        rule.enabled    = ( sel != 2 );
    }
    return changed;
}

/**
 * @brief Draws the selection, file type and precision overrides of an enabled phase as one row.
 * @param[in] id [const std::string&] Row label and id prefix.
 * @param[in] state [RowState] Row state.
 * @param[in,out] rule [OutputRule&] Phase rule; keys, format and precision are edited.
 * @param[in,out] texts [std::map<std::string, std::string>&] Edit text of each keys field, keyed by @p id.
 */
void phaseOverrideRow( const std::string& id, RowState state, OutputRule& rule, std::map<std::string, std::string>& texts ) {
    static const char* const kTypes[] = { "inherit", "npy", "ash", "txt" };

    auto it = texts.find( id );
    if ( it == texts.end() ) it = texts.emplace( id, joinComma( rule.keys ) ).first;

    RowOpts o;
    o.state = state;
    o.span  = true;
    o.desc  = "Matrices written by this phase (empty inherits the global selection), the file type of the phase (inherit uses --process output type) and its text precision (-1 inherits).";
    propertyRow( ( "  " + id ).c_str(), o, [&]( float w ) {
        const float gap  = Layout::px( 8.f );
        const float type = Layout::px( 96.f ), prec = Layout::px( 64.f );
        bool        changed = false;
        ImGui::SetNextItemWidth( std::max( 1.f, w - type - prec - 2.f * gap ) );
        if ( ImGui::InputTextWithHint( "##keys", "global selection", &it->second ) ) {
            rule.keys = splitComma( it->second );
            changed   = true;
        }
        int cur = 0;
        for ( int i = 1; i < 4; ++i )
            if ( rule.format_set && rule.format == kTypes[i] ) cur = i;
        ImGui::SameLine( 0.f, gap );
        int pick = cur;
        if ( choice( "##type", kTypes, 4, pick, type ) && pick != cur ) {
            rule.format_set = ( pick != 0 );
            rule.format     = pick != 0 ? kTypes[pick] : std::string();
            changed         = true;
        }
        int precision = rule.precision_set ? rule.precision : -1;
        ImGui::SameLine( 0.f, gap );
        if ( intField( "##prec", precision, prec, -1, 20 ) ) {
            rule.precision_set = precision >= 0;
            rule.precision     = precision >= 0 ? precision : -1;
            changed            = true;
        }
        return changed;
    } );
}

/**
 * @brief Switches every file output off or back to the default selection, as `--process output never` does.
 * @param[in,out] sys [SystemParameters&] Parameters whose output state is rewritten.
 * @param[in] disabled [bool] True for `--process output never`.
 */
void setOutputDisabled( SystemParameters& sys, bool disabled ) {
    sys.output_disabled = disabled;
    if ( disabled ) {
        sys.output_keys                   = { "never" };
        sys.do_output_history_matrix      = false;
        sys.output_plan.initial           = OutputRule{};
        sys.output_plan.final_rule        = OutputRule{};
        sys.output_plan.initial.configured = sys.output_plan.final_rule.configured = true;
        sys.output_plan.initial.enabled    = sys.output_plan.final_rule.enabled    = false;
        sys.output_plan.interval.configured = sys.output_plan.matrices.configured = false;
    } else {
        sys.output_keys                    = { "mat", "scalar" };
        sys.output_plan.initial            = OutputRule{};
        sys.output_plan.final_rule         = OutputRule{};
    }
}

}

void SetupWindow::renderOutputFiles( GuiContext& ctx ) {
    auto&          sys   = ctx.system();
    auto&          plan  = sys.output_plan;
    const RowState state = launchOnlyState( ctx );

    bool write = !sys.output_disabled;
    propertyRow( "Write files", { nullptr, state, "Off is `--process output never`: write nothing at all." },
                 [&]( float ) { return switchControl( "##setup_out_files", write ); } );
    if ( write != !sys.output_disabled ) setOutputDisabled( sys, !write );
    if ( sys.output_disabled ) return;

    phaseStateRow( "Initial state", "`--process output initial`: the state at t = 0.", state, plan.initial );
    if ( plan.initial.configured && plan.initial.enabled ) phaseOverrideRow( "initial", state, plan.initial, phase_texts_ );

    if ( phaseStateRow( "Interval series", "`--process output interval`: a series of states at a fixed cadence.", state, plan.interval ) &&
         plan.interval.enabled && plan.interval.configured && !sys.output_schedule.isOverridden( OutputChannel::Series ) )
        sys.output_schedule.set( OutputChannel::Series, defaultPhaseCadence( sys ) );
    if ( plan.interval.configured && plan.interval.enabled ) {
        const Cadence& cur = sys.output_schedule.effective( OutputChannel::Series );
        propertyRow( "  every", { nullptr, state, "Interval of the series: it = iterations, ps = simulation time, walltime = wall-clock seconds.", nullptr, true },
                     [&]( float ) {
                         const CadenceEdit e = cadenceEditor( "##out_interval_cad", cur, true, sys.p.dt );
                         if ( e.changed ) sys.output_schedule.set( OutputChannel::Series, e.value );
                         return e.changed;
                     } );
        plan.interval.cadence = sys.output_schedule.effective( OutputChannel::Series );
        phaseOverrideRow( "interval", state, plan.interval, phase_texts_ );
    }

    phaseStateRow( "Final state", "`--process output final`: the state at the end of the run.", state, plan.final_rule );
    if ( plan.final_rule.configured && plan.final_rule.enabled ) phaseOverrideRow( "final", state, plan.final_rule, phase_texts_ );

    {
        static std::string at_text;
        static bool        at_editing = false;
        if ( !at_editing ) at_text = formatAtTimes( plan.at_times );
        RowOpts o;
        o.state = state;
        o.span  = true;
        o.desc  = "`--process output at <times>`: full-matrix dumps at explicit times in fs, ps or ns, or a share of the run (50%). "
                  "Without `exactly` a dump is written at the first step at or past its time; with it one shorter step lands on the time. Empty = none.";
        propertyRow( "At times", o, [&]( float w ) {
            ImGui::SetNextItemWidth( w );
            (void)ImGui::InputTextWithHint( "##out_at", "5ps 12.3ps 50% exactly", &at_text );
            at_editing = ImGui::IsItemActive();
            if ( ImGui::IsItemDeactivatedAfterEdit() ) {
                std::vector<AtTime> parsed;
                if ( cli::parseAtText( at_text, parsed ) ) {
                    plan.at_times           = std::move( parsed );
                    plan.at_rule.configured = !plan.at_times.empty();
                    plan.at_rule.enabled    = true;
                }
                at_editing = false;
            }
            return false;
        } );
    }

    if ( phaseStateRow( "History matrices", "`--process output matrices`: frames of the history, written on the History channel.", state, plan.matrices ) ) {
        sys.do_output_history_matrix = plan.matrices.configured && plan.matrices.enabled;
        if ( sys.do_output_history_matrix && !sys.output_schedule.isOverridden( OutputChannel::History ) )
            sys.output_schedule.set( OutputChannel::History, defaultPhaseCadence( sys ) );
    }
    if ( plan.matrices.configured && plan.matrices.enabled ) {
        RowOpts o;
        o.state = state;
        o.span  = true;
        o.desc  = "Folder name under matrices/ for this launch's history frames (`--process output matrices batch <name>`).";
        propertyRow( "  batch", o, [&]( float w ) {
            ImGui::SetNextItemWidth( w );
            return ImGui::InputTextWithHint( "##out_batch", "auto (batch_000, ...)", &plan.batch );
        } );
        phaseOverrideRow( "matrices", state, plan.matrices, phase_texts_ );
    }
}

void SetupWindow::renderInitRandom( GuiContext& ctx, int part ) {
    auto&                      sys = ctx.system();
    const ParameterDescriptor* d   = ParameterRegistry::findParameter( "--initRandom" );
    const RowState             st  = launchOnlyState( ctx );
    const bool                 on  = sys.randomly_initialize_system;
    const char*                why = on ? nullptr : "Turn on random noise first.";

    RowOpts o;
    o.state = ( st == RowState::Normal && !on && part != 0 ) ? RowState::Disabled : st;
    o.why   = o.state == RowState::Disabled ? why : nullptr;

    if ( part == 0 ) {
        o.desc = d ? d->tooltip : nullptr;
        propertyRow( "Random noise", o, [&]( float ) { return switchControl( "##setup_initrandom", sys.randomly_initialize_system ); } );
    } else if ( part == 1 ) {
        o.desc = "Amplitude of the random draw (`--initRandom <amp> <seed> <type>`).";
        propertyRow( "Amplitude", o, [&]( float w ) {
            double amp = (double)sys.random_system_amplitude;
            NumberOpts n;
            n.min = 0.0;
            n.max = 1e9;
            n.fmt = "%.4g";
            if ( !numberField( "##amp", amp, w, n ) ) return false;
            sys.random_system_amplitude = (Type::real)amp;
            return true;
        } );
    } else if ( part == 2 ) {
        o.desc = "Distribution of the initial noise (`--initRandom <amp> <seed> <type>`).";
        o.span = true;
        propertyRow( "Distribution", o, [&]( float w ) {
            const char* names[3] = { cli::kInitNoiseTypes[0], cli::kInitNoiseTypes[1], cli::kInitNoiseTypes[2] };
            int         sel      = 1;
            for ( int i = 0; i < 3; ++i )
                if ( sys.init_noise_type == names[i] ) sel = i;
            if ( !choice( "##dist", names, 3, sel, w ) ) return false;
            sys.init_noise_type = names[sel];
            return true;
        } );
    } else {
        if ( sys.init_noise_type != "perlin" && o.state == RowState::Normal ) {
            o.state = RowState::Disabled;
            o.why   = "Needs distribution perlin.";
        }
        o.unit = Unit::kUm;
        o.desc = "Correlation length of the perlin noise (`corr <length>`).";
        propertyRow( "Correlation", o, [&]( float w ) {
            double corr = (double)sys.init_noise_correlation_length;
            NumberOpts n;
            n.min = 1e-6;
            n.max = 1e9;
            n.fmt = "%.4g";
            if ( !numberField( "##corr", corr, w, n ) ) return false;
            sys.init_noise_correlation_length = (Type::real)corr;
            return true;
        } );
    }
}

}

#endif
