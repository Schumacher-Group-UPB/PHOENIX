/**
 * @file control_processing.cpp
 * @brief Run and Output tabs: the processing-channel table and the FFT filter, committed through the parameter editor.
 */

#ifdef SFML_RENDER

#include "gui/windows/control_window.hpp"

#include <string>
#include "imgui.h"
#include "solver/solver.hpp"
#include "system/output_schedule.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/channel_table.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief A processing channel and the registry rows that edit its cadence and `at` list.
 */
struct ChannelBinding {
    const char*           id;          ///< ImGui id of the table row.
    const char*           label;       ///< Channel name in the table.
    const char*           tooltip;     ///< What the channel does.
    PHOENIX::OutputChannel channel;    ///< Channel in the output schedule.
    const char*           cadence_key; ///< Registry key of the cadence text (`inherit`, `never` or a clause).
    const char*           at_key;      ///< Registry key of the `at` text.
};

const ChannelBinding kChannels[] = {
    { "##ctl_gui", "GUI", "Display refresh: how often the matrix views and plots take a new frame.",
      PHOENIX::OutputChannel::Gui, "--outputCadenceGui", "--outputAtGui" },
    { "##ctl_points", "Points", "Feeds the tracked points (Time Evolution).",
      PHOENIX::OutputChannel::Points, "--outputCadencePoints", "--outputAtPoints" },
    { "##ctl_cuts", "Cuts", "Feeds the tracked cuts (Kymograph).",
      PHOENIX::OutputChannel::Cuts, "--outputCadenceCuts", "--outputAtCuts" },
    { "##ctl_stats", "Stats", "Feeds the matrix statistics and the observables.",
      PHOENIX::OutputChannel::Stats, "--outputCadenceStats", "--outputAtStats" },
    { "##ctl_history", "History", "Clock of the history matrices written by `--process output matrices`.",
      PHOENIX::OutputChannel::History, "--outputCadenceHistory", "--outputAtHistory" },
    { "##ctl_series", "Series", "Clock of the interval series written by `--process output interval`.",
      PHOENIX::OutputChannel::Series, "--outputCadenceSeries", "--outputAtSeries" },
    { "##ctl_stability", "Stability",
      "Divergence guard: scans the state for NaN/inf and tightens a default dt. Default: at 5% 10% 50% 100%, not the Output interval.",
      PHOENIX::OutputChannel::Stability, "--outputCadenceStability", "--outputAtStability" },
    { "##ctl_snapshot", "Snapshot",
      "Takes an in-memory snapshot of the full state (Snapshots window). Default: never; give it `at` times.",
      PHOENIX::OutputChannel::Snapshot, "--outputCadenceSnapshot", "--outputAtSnapshot" },
};

/**
 * @brief Commits one registry value through the parameter editor, so a running edit is timeline-recorded and a setup edit is written to the staged configuration.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters, solver and timeline.
 * @param[in] key [const char*] CLI key of the registry row.
 * @param[in] v [const ParamValue&] Value to commit.
 */
void commitKey( GuiContext& ctx, const char* key, const ParamValue& v ) {
    if ( const ParameterDescriptor* d = ParameterRegistry::findParameter( key ) )
        ctx.windows.parameters.commit( ctx, *d, v );
}

/**
 * @brief Commits the parts of a cadence that differ from the live one, each through its registry row.
 * @param[in,out] ctx [GuiContext&] GUI context.
 * @param[in] cur [const PHOENIX::Cadence&] Live cadence.
 * @param[in] next [const PHOENIX::Cadence&] Edited cadence.
 * @param[in] value_key [const char*] Registry key of the magnitude.
 * @param[in] unit_key [const char*] Registry key of the unit.
 * @param[in] exact_key [const char*] Registry key of the `exactly` flag, or null when the row has none.
 */
void commitCadenceParts( GuiContext& ctx, const PHOENIX::Cadence& cur, const PHOENIX::Cadence& next,
                         const char* value_key, const char* unit_key, const char* exact_key ) {
    if ( next.value != cur.value ) commitKey( ctx, value_key, ParamValue{ next.value } );
    if ( next.unit != cur.unit )
        commitKey( ctx, unit_key, ParamValue{ std::string( PHOENIX::cadenceUnitName( next.unit ) ) } );
    if ( exact_key && next.exact != cur.exact ) commitKey( ctx, exact_key, ParamValue{ next.exact } );
}

/**
 * @brief Commits an edit of one channel row: `never` or `inherit` first, then the `at` list, then the interval.
 * `never` clears the `at` list before it disables the cadence, because emptying the list of a disabled channel
 * returns it to the global cadence.
 * @param[in,out] ctx [GuiContext&] GUI context.
 * @param[in] b [const ChannelBinding&] Channel that was edited.
 * @param[in] e [const ChannelRowEdit&] What the row reported.
 */
void commitChannelEdit( GuiContext& ctx, const ChannelBinding& b, const ChannelRowEdit& e ) {
    if ( e.never ) {
        commitKey( ctx, b.at_key, ParamValue{ std::string() } );
        commitKey( ctx, b.cadence_key, ParamValue{ std::string( "never" ) } );
        return;
    }
    if ( e.inherit ) commitKey( ctx, b.cadence_key, ParamValue{ std::string( "inherit" ) } );
    if ( e.at ) commitKey( ctx, b.at_key, ParamValue{ PHOENIX::formatAtTimes( *e.at ) } );
    if ( e.cadence ) commitKey( ctx, b.cadence_key, ParamValue{ PHOENIX::formatCadenceClause( *e.cadence ) } );
}

/**
 * @brief Draws the global `Output` row and commits its edit.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the schedule and timestep.
 */
void renderOutputRow( GuiContext& ctx ) {
    auto& sys = ctx.system();

    ChannelRowSpec spec;
    spec.id      = "##ctl_output";
    spec.label   = "Output";
    spec.tooltip = "Global cadence (`--process output every ...`): the default interval of every channel except stability.\n"
                   "it = iterations, ps = simulation time, walltime = wall-clock seconds.";
    spec.cadence = sys.output_schedule.global;
    spec.start   = sys.output_schedule.global;
    spec.dt_ps   = sys.p.dt;

    const ChannelRowEdit e = channelPropertyRow( spec );
    if ( e.cadence )
        commitCadenceParts( ctx, sys.output_schedule.global, *e.cadence, "--outputCadence", "--outputCadenceUnit",
                            "--outputExact" );
}

}

void ControlWindow::renderChannels( GuiContext& ctx ) {
    auto& sys = ctx.system();

    const auto& sched = sys.output_schedule;
    renderOutputRow( ctx );
    for ( const ChannelBinding& b : kChannels ) {
        ChannelRowSpec spec;
        spec.id         = b.id;
        spec.label      = b.label;
        spec.tooltip    = b.tooltip;
        spec.cadence    = sched.effective( b.channel );
        spec.start      = sched.global;
        spec.overridden = sched.isOverridden( b.channel );
        spec.at         = &sched.at[static_cast<std::size_t>( static_cast<int>( b.channel ) )];
        spec.dt_ps      = sys.p.dt;
        commitChannelEdit( ctx, b, channelPropertyRow( spec ) );
    }
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    ImGui::TextWrapped( "Dimmed values inherit the Output interval; an outline marks a channel's own. Right-click a row for at times, exactly and never." );
    ImGui::PopStyleColor();
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
}

void ControlWindow::renderFftFilter( GuiContext& ctx ) {
    auto& sys = ctx.system();

    bool enabled = sys.fft_cadence.enabled;
    if ( propertyRow( "FFT filter", { nullptr, RowState::Normal, "FFT mask filter on/off (`--fft`). Off by default; enable to apply the filter at the interval below." },
                      [&]( float ) { return switchControl( "##fftenable", enabled ); } ) )
        commitKey( ctx, "--fftEnabled", ParamValue{ enabled } );

    bool once = sys.fft_cadence.once;
    if ( propertyRow( "Once", { nullptr, RowState::Normal, "`--fft ... once`: apply the filter at the first due step, then switch it off." },
                      [&]( float ) { return switchControl( "##fftonce", once ); } ) )
        commitKey( ctx, "--fftOnce", ParamValue{ once } );

    PHOENIX::Cadence next    = sys.fft_cadence;
    bool             changed = false;
    propertyRow( "Every", { nullptr, RowState::Normal, "Interval at which the filter is applied.", nullptr, true }, [&]( float w ) {
        const float unit_w = ImGui::CalcTextSize( "walltime" ).x + 2.f * ImGui::GetStyle().FramePadding.x;
        changed |= cadenceValueField( "##fftcad", next, false, sys.p.dt, std::max( 1.f, w - unit_w - ImGui::GetStyle().ItemSpacing.x ) );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( unit_w );
        changed |= cadenceUnitCombo( "##fftcad", next, true );
        return changed;
    } );
    if ( !changed ) return;

    const bool was_enabled = sys.fft_cadence.enabled;
    commitCadenceParts( ctx, sys.fft_cadence, next, "--fftCadence", "--fftCadenceUnit", nullptr );
    if ( !was_enabled ) commitKey( ctx, "--fftEnabled", ParamValue{ false } );
}

}

#endif
