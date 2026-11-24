/**
 * @file observables_window.cpp
 * @brief Observables window: define and plot user-defined figures of merit.
 */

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

namespace PHOENIX::Gui {

namespace {

const auto& kReducers = PHOENIX::Analysis::kObservableReducers; ///< Reducer names offered when adding an observable, from the parser table.
const auto& kKeys     = PHOENIX::Analysis::kObservableKeys; ///< Source key names offered when adding an observable, from the parser table.
constexpr int kMaxPlotSamples = 4000; ///< Maximum number of trailing samples copied into a plot series.

/**
 * @brief Golden-ratio hue cycle, so adjacent observables stay distinguishable.
 * @param[in] i [int] Observable index.
 * @return [ImVec4] Opaque colour for the index, spread by the golden-ratio hue step.
 */
ImVec4 cycleColor( int i ) {
    const float h = std::fmod( 0.61803398875f * (float)i, 1.0f );
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB( h, 0.65f, 0.95f, r, g, b );
    return ImVec4( r, g, b, 0.9f );
}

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

    ImGui::SetNextWindowSize( ImVec2( 720, 520 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, kObservablesWindowId, &open );

    if ( !ctx.hasSolver() ) {
        ImGui::TextDisabled( "No active run." );
        ImGui::TextWrapped( "Observables are scalar reductions of an expression over the grid "
                            "(e.g. `abs2(in(psi)) * gamma_c`). Define one below during a run." );
        endWindow();
        return;
    }

    auto body_define = [&]() {
    ImGui::SetNextItemWidth( 160.f );
    ImGui::InputText( "Name##obs_add", name_, sizeof( name_ ) );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 120.f );
    ImGui::Combo( "Reducer##obs_add", &reducer_, kReducers.data(), (int)kReducers.size() );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 110.f );
    ImGui::Combo( "Key##obs_add", &key_, kKeys.data(), (int)kKeys.size() );
    ImGui::SameLine();
    (void)inlineInt( "Every", "##obs_add", &every_, 1, 1000000, 90.f );
    if ( every_ < 1 ) every_ = 1;

    const float btn_w = 150.f;
    ImGui::SetNextItemWidth( ImGui::GetContentRegionAvail().x - btn_w - ImGui::GetStyle().ItemSpacing.x );
    ImGui::InputTextWithHint( "##obs_expr", "abs2(in(psi)) * gamma_c", expr_, sizeof( expr_ ) );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Pointwise expression: matrices via in(<m>) / <m>, parameters by name,\n"
                           "coord_x / coord_y, helpers cabs2/abs/real/imag/conj/... .\n"
                           "The reducer collapses the field to a scalar each sample." );
    ImGui::SameLine();

    const bool can_add = ( name_[0] != '\0' ) && ( expr_[0] != '\0' );
    bool add = false;
    {
        ScopedDisabled lock( !can_add );
        add = accentButton( "Add observable##obs_addbtn", ImVec2( btn_w, 0 ) );
    }

    if ( add ) {
        auto* eng = ctx.analysisEngine();
        PHOENIX::Analysis::ObservableSpec spec;
        spec.name       = name_;
        spec.expression = expr_;
        spec.reducer    = kReducers[reducer_];
        spec.key        = kKeys[key_];
        spec.every      = every_;
        std::string err;
        int         idx = -1;
        if ( eng ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            auto              lk = ctx.solver_ctl.displayLock();
            idx = eng->addObservable( spec, err );
        }
        if ( idx < 0 ) {
            status_ = err.empty() ? std::string( "No active run." ) : err;
        } else {
            status_ = "Added '" + spec.name + "' (" + spec.key + ")";
            name_[0] = '\0';
            ctx.system().ensureAnalysisChannel( PHOENIX::OutputChannel::Stats );
        }
    }
    if ( !status_.empty() ) {
        const bool err = status_.find( "collides" ) != std::string::npos
                      || status_.find( "error" ) != std::string::npos
                      || status_.find( "No active run" ) != std::string::npos
                      || status_.find( "expected" ) != std::string::npos;
        ImGui::TextColored( err ? Theme::warning() : Theme::success(), "%s", status_.c_str() );
    } else {
        ImGui::TextDisabled( "Scalar-key observables append a column to scalar.txt; analysis-key "
                             "observables are written as their own CSV at the end of the run." );
    }
    };

    ImGui::SeparatorText( "Define" );
    body_define();

    ImGui::Separator();
    renderSeries( ctx );

    endWindow();
}

void ObservablesWindow::renderSeries( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng || eng->observableCount() == 0 ) {
        ImGui::TextDisabled( "No observables defined yet." );
        return;
    }

    struct ObsData {
        int         index = -1;
        std::string name, reducer, key;
        std::vector<double> times, values;
    };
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
    if ( data.empty() ) { ImGui::TextDisabled( "No observables defined yet." ); return; }

    int remove_obs = -1;
    if ( ImGui::BeginTable( "##obs_table", 5,
                            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp ) ) {
        ImGui::TableSetupColumn( "Name" );
        ImGui::TableSetupColumn( "Reducer" );
        ImGui::TableSetupColumn( "Key" );
        ImGui::TableSetupColumn( "Latest" );
        ImGui::TableSetupColumn( "" );
        ImGui::TableHeadersRow();
        for ( const auto& d : data ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 ); ImGui::TextUnformatted( d.name.c_str() );
            ImGui::TableSetColumnIndex( 1 ); ImGui::TextUnformatted( d.reducer.c_str() );
            ImGui::TableSetColumnIndex( 2 ); ImGui::TextUnformatted( d.key.c_str() );
            ImGui::TableSetColumnIndex( 3 );
            if ( !d.values.empty() ) ImGui::Text( "%.6g", d.values.back() );
            else                     ImGui::TextDisabled( "-" );
            ImGui::TableSetColumnIndex( 4 );
            ImGui::PushID( d.index );
            if ( dangerButton( ICON_XMARK "##obsdel" ) ) remove_obs = d.index;
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if ( remove_obs >= 0 ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        eng->removeObservable( remove_obs );
        return;
    }

    (void)labeledSwitch( "Overlay all", show_all_, "##obs_overlay" );
    if ( !show_all_ ) {
        selected_ = std::clamp( selected_, 0, (int)data.size() - 1 );
        if ( ImGui::BeginCombo( "##obs_sel", data[(std::size_t)selected_].name.c_str() ) ) {
            for ( int i = 0; i < (int)data.size(); ++i ) {
                const bool sel = ( i == selected_ );
                if ( ImGui::Selectable( data[(std::size_t)i].name.c_str(), sel ) ) selected_ = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }

    if ( ImPlot::BeginPlot( "##obs_plot", ImVec2( -1.f, -1.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)" );
        ImPlot::SetupAxis( ImAxis_Y1, "Value" );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
        if ( show_all_ ) {
            for ( int i = 0; i < (int)data.size(); ++i ) {
                const auto& d = data[(std::size_t)i];
                const int   n = (int)std::min( d.times.size(), d.values.size() );
                if ( n < 1 ) continue;
                ImPlotSpec s; s.LineColor = cycleColor( i );
                ImPlot::PlotLine( d.name.c_str(), d.times.data(), d.values.data(), n, s );
            }
        } else {
            const auto& d = data[(std::size_t)selected_];
            const int   n = (int)std::min( d.times.size(), d.values.size() );
            if ( n >= 1 ) ImPlot::PlotLine( d.name.c_str(), d.times.data(), d.values.data(), n );
        }
        ImPlot::EndPlot();
    }
}

}

#endif
