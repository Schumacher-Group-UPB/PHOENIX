/**
 * @file setup_output_sections.cpp
 * @brief Setup window Configure tab sections: the output phase table and the initial-state noise card.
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
#include "gui/widgets/channel_table.hpp"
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
 * @param[in] id [const char*] ImGui id.
 * @param[in,out] rule [OutputRule&] Phase rule; `configured` and `enabled` are edited.
 * @return [bool] true when the state changed.
 */
bool phaseStateRow( const char* label, const char* id, OutputRule& rule ) {
    static const SegmentItem items[] = {
        { "default", Theme::accent(), "Not named on the command line: the run's global output rules apply." },
        { "on", Theme::accent(), "Write this phase (`--process output <phase> ...`)." },
        { "never", Theme::accent(), "Do not write this phase (`--process output <phase> never`)." },
    };
    int sel = !rule.configured ? 0 : ( rule.enabled ? 1 : 2 );
    formLabel( label );
    const bool changed = segmentedSingle( id, items, 3, sel );
    if ( changed ) {
        rule.configured = ( sel != 0 );
        rule.enabled    = ( sel != 2 );
    }
    formRowEnd();
    return changed;
}

/**
 * @brief Draws the selection, file type and precision overrides of an enabled phase.
 * @param[in] id [const std::string&] ImGui id prefix.
 * @param[in,out] rule [OutputRule&] Phase rule; keys, format and precision are edited.
 * @param[in,out] texts [std::map<std::string, std::string>&] Edit text of each keys field, keyed by @p id.
 */
void phaseOverrideRows( const std::string& id, OutputRule& rule, std::map<std::string, std::string>& texts ) {
    static const char* kTypes[] = { "inherit", "npy", "ash", "txt" };

    auto it = texts.find( id );
    if ( it == texts.end() ) it = texts.emplace( id, joinComma( rule.keys ) ).first;
    formLabel( "  matrices" );
    ImGui::SetNextItemWidth( Layout::fieldLg() );
    if ( ImGui::InputTextWithHint( ( id + "_keys" ).c_str(), "global selection", &it->second ) )
        rule.keys = splitComma( it->second );
    attachTooltip( "Comma-separated matrices written by this phase; empty inherits the global selection." );

    int type = 0;
    for ( int i = 1; i < 4; ++i )
        if ( rule.format_set && rule.format == kTypes[i] ) type = i;
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldSm() );
    if ( ImGui::BeginCombo( ( id + "_type" ).c_str(), kTypes[type] ) ) {
        for ( int i = 0; i < 4; ++i )
            if ( ImGui::Selectable( kTypes[i], i == type ) ) {
                rule.format_set = ( i != 0 );
                rule.format     = i != 0 ? kTypes[i] : std::string();
            }
        ImGui::EndCombo();
    }
    attachTooltip( "File type of this phase (`type`); inherit uses --process output type." );

    int precision = rule.precision_set ? rule.precision : -1;
    ImGui::SameLine();
    ImGui::SetNextItemWidth( Layout::fieldXs() );
    if ( dragOrEditInt( ( id + "_prec" ).c_str(), &precision, 1.f, -1, 20 ) ) {
        rule.precision_set = precision >= 0;
        rule.precision     = precision >= 0 ? precision : -1;
    }
    attachTooltip( "Text precision of this phase (`precision`); -1 inherits --process output precision." );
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

/**
 * @brief Applies the edit of one channel row to the staged schedule: `never` or `inherit`, then the `at` list, then the interval.
 * @param[in,out] sched [OutputSchedule&] Staged schedule.
 * @param[in] channel [OutputChannel] Channel that was edited.
 * @param[in] e [const ChannelRowEdit&] What the row reported.
 */
void applyChannelEdit( OutputSchedule& sched, OutputChannel channel, const ChannelRowEdit& e ) {
    const std::size_t ci = static_cast<std::size_t>( channel );
    if ( e.never ) sched.disable( channel );
    if ( e.inherit ) sched.clear( channel );
    if ( e.at ) {
        if ( e.at->empty() ) {
            sched.at[ci].clear();
            if ( sched.isOverridden( channel ) && !sched.effective( channel ).enabled ) sched.clear( channel );
        } else {
            sched.setAt( channel, *e.at );
        }
    }
    if ( e.cadence ) sched.set( channel, *e.cadence );
}

/**
 * @brief Draws the processing-channel table: the global cadence and one row per channel.
 * @param[in,out] sys [SystemParameters&] Parameters whose output schedule is edited.
 */
void channelTable( SystemParameters& sys ) {
    if ( !beginChannelTable( "##setup_channels" ) ) return;
    auto& sched = sys.output_schedule;

    ChannelRowSpec all;
    all.id      = "##proc_global";
    all.label   = "Output";
    all.tooltip = "Default interval of every channel except stability (`--process output every ...`).\n"
                  "it = iterations, ps = simulation time, walltime = wall-clock seconds.";
    all.cadence = sched.global;
    all.start   = sched.global;
    all.dt_ps   = sys.p.dt;
    if ( const ChannelRowEdit e = channelTableRow( all ); e.cadence ) sched.global = *e.cadence;

    const struct { OutputChannel channel; const char* label; const char* id; } rows[] = {
        { OutputChannel::Gui, "GUI", "##proc_gui" },       { OutputChannel::Points, "Points", "##proc_points" },
        { OutputChannel::Cuts, "Cuts", "##proc_cuts" },    { OutputChannel::Stats, "Stats", "##proc_stats" },
        { OutputChannel::History, "History", "##proc_history" },
        { OutputChannel::Stability, "Stability", "##proc_stability" },
        { OutputChannel::Snapshot, "Snapshot", "##proc_snapshot" },
    };
    for ( const auto& r : rows ) {
        ChannelRowSpec spec;
        spec.id         = r.id;
        spec.label      = r.label;
        spec.cadence    = sched.effective( r.channel );
        spec.start      = sched.global;
        spec.overridden = sched.isOverridden( r.channel );
        spec.at         = &sched.at[static_cast<std::size_t>( r.channel )];
        spec.dt_ps      = sys.p.dt;
        applyChannelEdit( sched, r.channel, channelTableRow( spec ) );
    }
    endChannelTable();
}

}

void SetupWindow::renderOutputSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    bool none = sys.output_disabled;
    if ( labeledSwitch( "No file output", none, "##setup_out_never" ) ) setOutputDisabled( sys, none );
    attachTooltip( "`--process output never`: write nothing at all." );
    if ( !none ) {
        formSectionHeader( "Files" );
        renderOutputPhases( ctx );
    }

    formSectionHeader( "Processing channels" );
    channelTable( sys );
}

void SetupWindow::renderOutputPhases( GuiContext& ctx ) {
    auto& sys  = ctx.system();
    auto& plan = sys.output_plan;

    if ( phaseStateRow( "Initial state", "##setup_out_initial", plan.initial ) ) {}
    if ( plan.initial.configured && plan.initial.enabled ) phaseOverrideRows( "##out_initial", plan.initial, phase_texts_ );

    if ( phaseStateRow( "Interval series", "##setup_out_interval", plan.interval ) && plan.interval.enabled &&
         plan.interval.configured && !sys.output_schedule.isOverridden( OutputChannel::Series ) )
        sys.output_schedule.set( OutputChannel::Series, defaultPhaseCadence( sys ) );
    if ( plan.interval.configured && plan.interval.enabled ) {
        formLabel( "  every" );
        const Cadence& cur = sys.output_schedule.effective( OutputChannel::Series );
        const CadenceEdit e = cadenceEditor( "##out_interval_cad", cur, true, sys.p.dt );
        if ( e.changed ) sys.output_schedule.set( OutputChannel::Series, e.value );
        plan.interval.cadence = sys.output_schedule.effective( OutputChannel::Series );
        formRowEnd();
        phaseOverrideRows( "##out_interval", plan.interval, phase_texts_ );
    }

    if ( phaseStateRow( "Final state", "##setup_out_final", plan.final_rule ) ) {}
    if ( plan.final_rule.configured && plan.final_rule.enabled )
        phaseOverrideRows( "##out_final", plan.final_rule, phase_texts_ );

    {
        static std::string at_text;
        static bool        at_editing = false;
        if ( !at_editing ) at_text = formatAtTimes( plan.at_times );
        formLabel( "At times" );
        ImGui::SetNextItemWidth( Layout::fieldXl() );
        (void)ImGui::InputTextWithHint( "##out_at", "5ps 12.3ps 50% exactly", &at_text );
        at_editing = ImGui::IsItemActive();
        attachTooltip( "`--process output at <times>`: full-matrix dumps (<name>_at_<t>) at explicit times in fs, ps or ns, or a share\n"
                       "of the run (50%). Without `exactly` a dump is written at the first step at or past its time and the\n"
                       "timestep is not changed; with it one shorter step lands on the time. Empty = none." );
        if ( ImGui::IsItemDeactivatedAfterEdit() ) {
            std::vector<AtTime> parsed;
            if ( cli::parseAtText( at_text, parsed ) ) {
                plan.at_times = std::move( parsed );
                plan.at_rule.configured = !plan.at_times.empty();
                plan.at_rule.enabled = true;
            }
            at_editing = false;
        }
        formRowEnd();
    }

    if ( phaseStateRow( "History matrices", "##setup_out_matrices", plan.matrices ) ) {
        sys.do_output_history_matrix = plan.matrices.configured && plan.matrices.enabled;
        if ( sys.do_output_history_matrix && !sys.output_schedule.isOverridden( OutputChannel::History ) )
            sys.output_schedule.set( OutputChannel::History, defaultPhaseCadence( sys ) );
    }
    if ( plan.matrices.configured && plan.matrices.enabled ) {
        formLabel( "  batch" );
        ImGui::SetNextItemWidth( Layout::fieldLg() );
        (void)ImGui::InputTextWithHint( "##out_batch", "auto (batch_000, ...)", &plan.batch );
        attachTooltip( "Folder name under matrices/ for this launch's history frames (`--process output matrices batch <name>`)." );
        phaseOverrideRows( "##out_matrices", plan.matrices, phase_texts_ );
    }
}

void SetupWindow::renderInitialStateSection( GuiContext& ctx ) {
    auto&                      sys = ctx.system();
    const ParameterDescriptor* d   = ParameterRegistry::findParameter( "--initRandom" );

    ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    ImGui::TextWrapped( "Envelopes (initial states, pumps, potentials) are `--envelope` clauses: edit them in the "
                        "Runstring section, or open the Envelope Editor after launching with Start paused." );
    ImGui::PopStyleColor();

    (void)labeledSwitch( d && d->display_name ? d->display_name : "Randomize initial state",
                         sys.randomly_initialize_system, "##setup_initrandom" );
    if ( d && d->tooltip ) attachTooltip( "%s", d->tooltip );
    if ( !sys.randomly_initialize_system ) return;

    double amp = (double)sys.random_system_amplitude;
    formLabel( "Amplitude" );
    ImGui::SetNextItemWidth( Layout::fieldMd() );
    if ( dragOrEditDouble( "##setup_initrandom_amp", &amp, 0.0f, 0.0, 1e9, "%.4g" ) )
        sys.random_system_amplitude = (Type::real)amp;
    formRowEnd();

    if ( const ParameterDescriptor* seed = ParameterRegistry::findParameter( "--seed" ); seed && seed->set ) {
        int value = (int)sys.random_seed;
        formLabel( "Seed" );
        ImGui::SetNextItemWidth( Layout::fieldMd() );
        if ( dragOrEditInt( "##setup_initrandom_seed", &value, 1.f, 0, 2147483647 ) )
            seed->set( sys, ParamValue{ value } );
        attachTooltip( "Seed of this initial draw; it is also the --seed of the stochastic stream." );
        formRowEnd();
    }

    std::vector<SegmentItem> items;
    int                      sel = 0;
    int                      n   = 0;
    for ( const char* name : cli::kInitNoiseTypes ) {
        items.push_back( { name, Theme::accent(), "Distribution of the initial noise (`--initRandom <amp> <seed> <type>`)." } );
        if ( sys.init_noise_type == name ) sel = n;
        ++n;
    }
    formLabel( "Distribution" );
    if ( segmentedSingle( "##setup_initrandom_type", items.data(), (int)items.size(), sel ) )
        sys.init_noise_type = cli::kInitNoiseTypes[sel];
    formRowEnd();

    if ( sys.init_noise_type == "perlin" ) {
        double corr = (double)sys.init_noise_correlation_length;
        formLabel( "Correlation" );
        ImGui::SetNextItemWidth( Layout::fieldMd() );
        if ( dragOrEditDouble( "##setup_initrandom_corr", &corr, 0.0f, 1e-6, 1e9, "%.4g" ) )
            sys.init_noise_correlation_length = (Type::real)corr;
        attachTooltip( "Correlation length of the perlin noise (`corr <length>`)." );
        formRowEnd();
    }
}

}

#endif
