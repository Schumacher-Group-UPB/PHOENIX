/**
 * @file observables_window.cpp
 * @brief Observables window: define and plot user-defined figures of merit.
 */

#include "gui/windows/window_registry.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/observables_window.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "imgui.h"
#include "implot.h"

#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "analysis/vocabulary.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/detail/analysis_form.hpp"

namespace PHOENIX::Gui {

using namespace analysis_form;

namespace {

const auto& kReducers = PHOENIX::Analysis::kObservableReducers; ///< Reducer names offered when adding an observable, from the parser table.
const auto& kKeys     = PHOENIX::Analysis::kObservableKeys; ///< Source key names offered when adding an observable, from the parser table.
constexpr int kMaxPlotSamples = 4000; ///< Maximum number of trailing samples copied into a plot series.

/**
 * @brief Copies the newest @p cap samples of @p src into @p out.
 * @param[in] src [const std::vector<double>&] Full series.
 * @param[in] cap [int] Maximum number of samples to copy.
 * @param[in,out] out [std::vector<double>&] Receives the trailing samples, replacing its contents.
 */
void tailFloats( const std::vector<double>& src, int cap, std::vector<double>& out ) {
    const int n = (int)src.size();
    const int start = std::max( 0, n - cap );
    out.assign( src.begin() + start, src.end() );
}

}

void ObservablesWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    beginWindow( ctx, kObservablesWindowId, &open, 0, WindowSize::Medium );

    if ( !ctx.hasSolver() ) {
        if ( emptyState( ICON_CHART_LINE, "No active run. Observables are scalar reductions of an expression over the grid "
                                          "(for example `abs2(in(psi)) * gamma_c`); define one here once a run is going.", "Launch" ) )
            ctx.windows.setup.requestLaunch( ctx );
        endWindow();
        return;
    }

    auto* eng = ctx.analysisEngine();
    const bool none = !eng || eng->observableCount() == 0;
    if ( none )
        (void)emptyState( ICON_CHART_LINE, "No observables yet. Fill in the form below and press Add observable; "
                                           "the series appears here and is written to scalar.txt or its own CSV." );

    if ( sectionBegin( "##obs_form", Icon::kObservables, "New observable", { none } ) )
        renderDefineForm( ctx );
    sectionEnd();

    if ( !none ) renderSeries( ctx );

    endWindow();
}

void ObservablesWindow::renderDefineForm( GuiContext& ctx ) {
    (void)labeledRow( "Name", Layout::fieldLg(), [&] { return ImGui::InputText( "##obs_name", name_, sizeof( name_ ) ); } );
    attachTooltip( "Column or file name of the observable." );
    (void)labeledRow( "Expression", 0.f, [&] {
        return ImGui::InputTextWithHint( "##obs_expr", "abs2(in(psi)) * gamma_c", expr_, sizeof( expr_ ) );
    } );
    attachTooltip( "Pointwise expression: matrices via in(<m>) / <m>, parameters by name,\n"
                   "coord_x / coord_y, helpers cabs2/abs/real/imag/conj/... .\n"
                   "The reducer collapses the field to a scalar each sample." );
    (void)labeledRow( "Reduce by", Layout::fieldMd(), [&] {
        return choice( "##obs_red", kReducers.data(), (int)kReducers.size(), reducer_, Layout::fieldMd() );
    } );
    attachTooltip( "How the field is collapsed to one number per sample." );
    (void)labeledRow( "Output", Layout::fieldMd(), [&] {
        return choice( "##obs_key", kKeys.data(), (int)kKeys.size(), key_, Layout::fieldMd() );
    } );
    attachTooltip( "scalar: append a column to scalar.txt.\n"
                   "analysis: write the series as its own CSV at the end of the run." );
    (void)labeledRow( "Every (samples)", Layout::fieldSm(), [&] {
        const bool changed = dragOrEditInt( "##obs_every", &every_, 0.f, 1, 1000000, "%d" );
        every_ = std::max( every_, 1 );
        return changed;
    } );
    attachTooltip( "`every`: sample every N cadence hits (analysis output only)." );

    const bool can_add = ( name_[0] != '\0' ) && ( expr_[0] != '\0' );
    {
        ScopedDisabled lock( !can_add );
        if ( accentButton( "Add observable##obs_addbtn" ) ) addObservable( ctx );
    }
    if ( !can_add ) attachTooltip( "Enter a name and an expression first." );

    if ( !status_.empty() )
        ImGui::TextColored( status_is_error_ ? Theme::warning() : Theme::success(), "%s", status_.c_str() );
}

void ObservablesWindow::addObservable( GuiContext& ctx ) {
    PHOENIX::Analysis::ObservableSpec spec;
    spec.name       = name_;
    spec.expression = expr_;
    spec.reducer    = kReducers[reducer_];
    spec.key        = kKeys[key_];
    spec.every      = every_;
    std::string err;
    int         idx = -1;
    if ( auto* eng = ctx.analysisEngine() ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        idx = eng->addObservable( spec, err );
    }
    status_is_error_ = idx < 0;
    if ( idx < 0 ) {
        status_ = err.empty() ? std::string( "No active run." ) : err;
        return;
    }
    status_ = "Added '" + spec.name + "' (" + spec.key + ")";
    name_[0] = '\0';
    ctx.system().ensureAnalysisChannel( PHOENIX::OutputChannel::Stats );
}

void ObservablesWindow::renderSeries( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    std::vector<ObsData> data;
    {
        auto lk = ctx.solver_ctl.displayLock();
        data.reserve( (std::size_t)eng->observableCount() );
        for ( int i = 0; i < eng->observableCount(); ++i ) {
            PHOENIX::Analysis::ObservableSeriesView v;
            if ( !eng->observableAt( i, v ) || !v.times || !v.values ) continue;
            ObsData d;
            d.index = i;
            d.name = v.name; d.reducer = v.reducer; d.key = v.key;
            tailFloats( *v.times, kMaxPlotSamples, d.times );
            tailFloats( *v.values, kMaxPlotSamples, d.values );
            data.push_back( std::move( d ) );
        }
    }
    if ( data.empty() ) return;

    if ( renderTable( ctx, data ) ) return;
    renderPlot( data );
}

bool ObservablesWindow::renderTable( GuiContext& ctx, const std::vector<ObsData>& data ) {
    int remove_obs = -1;
    const float table_h = std::min( ImGui::GetFrameHeightWithSpacing() * ( (float)data.size() + 1.f ) + 4.f,
                                    ImGui::GetContentRegionAvail().y * 0.35f );
    if ( beginDataTable( "##obs_table", { { "Name" }, { "Reduce by" }, { "Output" }, { "Latest value" },
                                          { "", ImGuiTableColumnFlags_WidthFixed, 32.f } },
                         ImGuiTableFlags_ScrollY, ImVec2( 0.f, table_h ) ) ) {
        for ( const auto& d : data ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 ); ImGui::TextUnformatted( d.name.c_str() );
            ImGui::TableSetColumnIndex( 1 ); ImGui::TextUnformatted( d.reducer.c_str() );
            ImGui::TableSetColumnIndex( 2 ); ImGui::TextUnformatted( d.key.c_str() );
            ImGui::TableSetColumnIndex( 3 );
            if ( !d.values.empty() ) ImGui::TextUnformatted( formatValue( d.values.back(), Unit::Kind::Generic, false ).c_str() );
            else                     ImGui::TextDisabled( "-" );
            ImGui::TableSetColumnIndex( 4 );
            ImGui::PushID( d.index );
            if ( dangerButton( ICON_XMARK "##obsdel" ) ) remove_obs = d.index;
            attachTooltip( "Remove this observable" );
            ImGui::PopID();
        }
        endDataTable();
    }
    if ( remove_obs < 0 ) return false;
    auto* eng = ctx.analysisEngine();
    ScopedSolverPause pause( ctx.solver_ctl );
    auto              lk = ctx.solver_ctl.displayLock();
    eng->removeObservable( remove_obs );
    return true;
}

void ObservablesWindow::renderPlot( const std::vector<ObsData>& data ) {
    (void)labeledSwitch( "Overlay all", show_all_, "##obs_overlay" );
    if ( !show_all_ ) {
        selected_ = std::clamp( selected_, 0, (int)data.size() - 1 );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldLg() );
        if ( comboBegin( "##obs_sel", data[(std::size_t)selected_].name.c_str() ) ) {
            for ( int i = 0; i < (int)data.size(); ++i ) {
                const bool sel = ( i == selected_ );
                if ( ImGui::Selectable( data[(std::size_t)i].name.c_str(), sel ) ) selected_ = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }

    if ( !ImPlot::BeginPlot( "##obs_plot", ImVec2( -1.f, -1.f ) ) ) return;
    ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Time", Unit::Kind::Time ).c_str() );
    ImPlot::SetupAxis( ImAxis_Y1, "Value" );
    ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3g" );
    const int first = show_all_ ? 0 : selected_;
    const int last  = show_all_ ? (int)data.size() : selected_ + 1;
    for ( int i = first; i < last; ++i ) {
        const auto& d = data[(std::size_t)i];
        const int   n = (int)std::min( d.times.size(), d.values.size() );
        if ( n < 1 ) continue;
        ImPlotSpec s;
        s.LineColor = Theme::seriesColor( i, 0.9f );
        ImPlot::PlotLine( d.name.c_str(), d.times.data(), d.values.data(), n, s );
    }
    ImPlot::EndPlot();
}

}

#endif
