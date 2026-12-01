/**
 * @file control_processing.cpp
 * @brief Control window: the processing-channel table and the FFT filter, committed live through the registry.
 */

#ifdef SFML_RENDER

#include "gui/windows/control_window.hpp"

#include <string>
#include "imgui.h"
#include "solver/solver.hpp"
#include "system/output_schedule.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/channel_table.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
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
 * @brief Commits one registry value through the Parameters window's apply path, so it is timeline-recorded.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters, solver and timeline.
 * @param[in] key [const char*] CLI key of the registry row.
 * @param[in] v [const ParamValue&] Value to commit.
 */
void commitKey( GuiContext& ctx, const char* key, const ParamValue& v ) {
    if ( const ParameterDescriptor* d = ParameterRegistry::findParameter( key ) )
        ctx.windows.parameters.commitParameter( ctx, *d, v );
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

    const ChannelRowEdit e = channelTableRow( spec );
    if ( e.cadence )
        commitCadenceParts( ctx, sys.output_schedule.global, *e.cadence, "--outputCadence", "--outputCadenceUnit",
                            "--outputExact" );
}

}

void ControlWindow::renderProcessing( GuiContext& ctx, bool save_clicked, bool open ) {
    auto& sys = ctx.system();

    if ( save_clicked ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, 1, "_manual" );
    }

    if ( !open ) return;

    const auto& sched = sys.output_schedule;
    if ( beginChannelTable( "##ctl_channels" ) ) {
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
            commitChannelEdit( ctx, b, channelTableRow( spec ) );
        }
        endChannelTable();
    }

    ImGui::Spacing();
    renderFftFilter( ctx );
}

void ControlWindow::renderFftFilter( GuiContext& ctx ) {
    auto& sys = ctx.system();

    bool enabled = sys.fft_cadence.enabled;
    if ( labeledSwitch( "FFT filter", enabled, "##fftenable" ) )
        commitKey( ctx, "--fftEnabled", ParamValue{ enabled } );
    attachTooltip( "FFT mask filter on/off (`--fft`). Off by default; enable to apply the filter at the interval below." );

    ImGui::SameLine();
    bool once = sys.fft_cadence.once;
    if ( toggleChip( "once##fftonce", once, Theme::accent() ) )
        commitKey( ctx, "--fftOnce", ParamValue{ once } );
    attachTooltip( "`--fft ... once`: apply the filter at the first due step, then switch it off." );

    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled( "every" );
    ImGui::SameLine();
    const CadenceEdit e = cadenceEditor( "fftcad", sys.fft_cadence, false, sys.p.dt, false );
    if ( !e.changed ) return;

    const bool was_enabled = sys.fft_cadence.enabled;
    commitCadenceParts( ctx, sys.fft_cadence, e.value, "--fftCadence", "--fftCadenceUnit", nullptr );
    if ( !was_enabled ) commitKey( ctx, "--fftEnabled", ParamValue{ false } );
}

}

#endif
