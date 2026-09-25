#include "gui/windows/analysis_window.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "imgui.h"
#include "implot.h"

#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"

namespace PHOENIX::Gui {

namespace {

const char* kRadialComps[] = { "abs2", "abs", "re", "im" };
constexpr int kMaxPlotSamples = 4000; ///< cap copied samples to keep the GUI smooth

/** @brief Stable per-index colour (golden-ratio hue cycle), alpha 0.9. */
ImVec4 cycleColor( int i ) {
    const float h = std::fmod( 0.61803398875f * (float)i, 1.0f );
    float r, g, b;
    ImGui::ColorConvertHSVtoRGB( h, 0.65f, 0.95f, r, g, b );
    return ImVec4( r, g, b, 0.9f );
}

/** @brief Copy the trailing @p cap samples of a double series into floats. */
void tailFloats( const std::vector<double>& src, int cap, std::vector<double>& out ) {
    const int n = (int)src.size();
    const int start = std::max( 0, n - cap );
    out.assign( src.begin() + start, src.end() );
}

} // namespace

void AnalysisWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 760, 560 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, kAnalysisWindowId, &open );

    if ( !ctx.hasSolver() ) {
        ImGui::TextDisabled( "No active run." );
        ImGui::TextWrapped( "Observables (from the system's `-- Observables --` section) and "
                            "--trackRadial/--trackMode tracks are sampled during a run." );
        endWindow();
        return;
    }

    if ( ImGui::BeginTabBar( "##analysis_tabs" ) ) {
        if ( ImGui::BeginTabItem( "Observables##obs" ) ) { renderObservables( ctx ); ImGui::EndTabItem(); }
        if ( ImGui::BeginTabItem( "Radial##rad" ) )      { renderRadial( ctx );      ImGui::EndTabItem(); }
        if ( ImGui::BeginTabItem( "Mode##mode" ) )       { renderMode( ctx );        ImGui::EndTabItem(); }
        ImGui::EndTabBar();
    }

    endWindow();
}

void AnalysisWindow::renderObservables( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng || eng->observableCount() == 0 ) {
        ImGui::TextDisabled( "The active system declares no `-- Observables --`." );
        return;
    }

    // Snapshot the series under the display lock (the solver thread samples
    // through it), then draw unlocked.
    struct ObsData {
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
            d.name = v.name; d.reducer = v.reducer; d.key = v.key;
            tailFloats( *v.times, kMaxPlotSamples, d.times );
            tailFloats( *v.values, kMaxPlotSamples, d.values );
            data.push_back( std::move( d ) );
        }
    }
    if ( data.empty() ) { ImGui::TextDisabled( "No observable data yet." ); return; }

    if ( ImGui::BeginTable( "##obs_table", 4,
                            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp ) ) {
        ImGui::TableSetupColumn( "Name" );
        ImGui::TableSetupColumn( "Reducer" );
        ImGui::TableSetupColumn( "Key" );
        ImGui::TableSetupColumn( "Latest" );
        ImGui::TableHeadersRow();
        for ( const auto& d : data ) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 ); ImGui::TextUnformatted( d.name.c_str() );
            ImGui::TableSetColumnIndex( 1 ); ImGui::TextUnformatted( d.reducer.c_str() );
            ImGui::TableSetColumnIndex( 2 ); ImGui::TextUnformatted( d.key.c_str() );
            ImGui::TableSetColumnIndex( 3 );
            if ( !d.values.empty() ) ImGui::Text( "%.6g", d.values.back() );
            else                     ImGui::TextDisabled( "-" );
        }
        ImGui::EndTable();
    }

    ImGui::Checkbox( "Overlay all", &show_all_observables_ );
    if ( !show_all_observables_ ) {
        selected_observable_ = std::clamp( selected_observable_, 0, (int)data.size() - 1 );
        if ( ImGui::BeginCombo( "##obs_sel", data[(std::size_t)selected_observable_].name.c_str() ) ) {
            for ( int i = 0; i < (int)data.size(); ++i ) {
                const bool sel = ( i == selected_observable_ );
                if ( ImGui::Selectable( data[(std::size_t)i].name.c_str(), sel ) ) selected_observable_ = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }

    if ( ImPlot::BeginPlot( "##obs_plot", ImVec2( -1.f, -1.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)" );
        ImPlot::SetupAxis( ImAxis_Y1, "Value" );
        ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
        if ( show_all_observables_ ) {
            for ( int i = 0; i < (int)data.size(); ++i ) {
                const auto& d = data[(std::size_t)i];
                const int   n = (int)std::min( d.times.size(), d.values.size() );
                if ( n < 1 ) continue;
                ImPlotSpec s; s.LineColor = cycleColor( i );
                ImPlot::PlotLine( d.name.c_str(), d.times.data(), d.values.data(), n, s );
            }
        } else {
            const auto& d = data[(std::size_t)selected_observable_];
            const int   n = (int)std::min( d.times.size(), d.values.size() );
            if ( n >= 1 ) ImPlot::PlotLine( d.name.c_str(), d.times.data(), d.values.data(), n );
        }
        ImPlot::EndPlot();
    }
}

void AnalysisWindow::renderRadial( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return;

    // --- add controls ---
    ImGui::TextUnformatted( "Add a radial profile track" );
    if ( ctx.matrices.count() > 0 ) {
        radial_matrix_ = std::clamp( radial_matrix_, 0, ctx.matrices.count() - 1 );
        if ( ImGui::BeginCombo( "Matrix##rad_add", ctx.matrices[radial_matrix_].label.c_str() ) ) {
            for ( int i = 0; i < ctx.matrices.count(); ++i ) {
                const bool sel = ( i == radial_matrix_ );
                if ( ImGui::Selectable( ctx.matrices[i].label.c_str(), sel ) ) radial_matrix_ = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }
    ImGui::DragFloat2( "Center (x,y)", &radial_cx_, 0.1f );
    ImGui::DragFloat( "Radius (0=edge)", &radial_radius_, 0.1f, 0.f, 0.f, "%.3f" );
    ImGui::InputInt( "Bins", &radial_bins_ );
    if ( radial_bins_ < 1 ) radial_bins_ = 1;
    if ( radial_bins_ > 1024 ) radial_bins_ = 1024;
    ImGui::Combo( "Component##rad", &radial_comp_, kRadialComps, IM_ARRAYSIZE( kRadialComps ) );
    ImGui::InputText( "Tag##rad", radial_tag_, sizeof( radial_tag_ ) );
    if ( ImGui::Button( "Add radial track" ) && ctx.matrices.count() > 0 ) {
        PHOENIX::Analysis::RadialTrackSpec spec;
        spec.matrix   = ctx.matrices[radial_matrix_].name;
        spec.center_x = radial_cx_;
        spec.center_y = radial_cy_;
        spec.radius   = radial_radius_;
        spec.bins     = radial_bins_;
        spec.comp     = kRadialComps[radial_comp_];
        spec.tag      = radial_tag_[0] ? std::string( radial_tag_ )
                                       : ( "radial" + std::to_string( eng->radialCount() + 1 ) );
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        radial_selected_ = eng->addRadial( spec );
    }

    if ( eng->radialCount() == 0 ) {
        ImGui::TextDisabled( "No radial tracks. Add one above, or pass `--trackRadial ...` at launch." );
        return;
    }

    ImGui::Separator();
    radial_selected_ = std::clamp( radial_selected_, 0, eng->radialCount() - 1 );
    if ( ImGui::BeginListBox( "##rad_list", ImVec2( -1.f, 80.f ) ) ) {
        for ( int i = 0; i < eng->radialCount(); ++i ) {
            PHOENIX::Analysis::RadialSeriesView v;
            if ( !eng->radialAt( i, v ) ) continue;
            const std::string label = v.matrix + "  [" + ( v.tag.empty() ? "?" : v.tag ) + "]";
            const bool sel = ( i == radial_selected_ );
            if ( ImGui::Selectable( label.c_str(), sel ) ) radial_selected_ = i;
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndListBox();
    }

    // Snapshot the selected track under the lock.
    PHOENIX::Analysis::RadialSeriesView rv;
    std::vector<double> times;
    std::vector<std::vector<double>> profiles;
    int bins = 0;
    {
        auto lk = ctx.solver_ctl.displayLock();
        if ( !eng->radialAt( radial_selected_, rv ) || !rv.times || !rv.profiles ) return;
        bins = rv.bins;
        tailFloats( *rv.times, kMaxPlotSamples, times );
        const int n = (int)rv.profiles->size();
        const int start = std::max( 0, n - kMaxPlotSamples );
        profiles.assign( rv.profiles->begin() + start, rv.profiles->end() );
    }
    if ( profiles.empty() ) { ImGui::TextDisabled( "No samples yet." ); return; }

    ImGui::Text( "Latest radial profile (%d bins)", bins );
    if ( ImPlot::BeginPlot( "##rad_latest", ImVec2( -1.f, 180.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "r (bin index)" );
        ImPlot::SetupAxis( ImAxis_Y1, "value" );
        const auto& prof = profiles.back();
        std::vector<double> x( prof.size() );
        for ( std::size_t k = 0; k < prof.size(); ++k ) x[k] = (double)k + 0.5;
        ImPlot::PlotLine( "profile", x.data(), prof.data(), (int)prof.size() );
        ImPlot::EndPlot();
    }

    radial_bin_sel_ = std::clamp( radial_bin_sel_, 0, std::max( 0, bins - 1 ) );
    if ( bins > 1 ) {
        ImGui::SliderInt( "History bin##rad", &radial_bin_sel_, 0, bins - 1 );
        ImGui::Text( "Selected bin vs time" );
        if ( ImPlot::BeginPlot( "##rad_hist", ImVec2( -1.f, 180.f ) ) ) {
            ImPlot::SetupAxis( ImAxis_X1, "Time (ps)" );
            ImPlot::SetupAxis( ImAxis_Y1, "value" );
            std::vector<double> y( profiles.size() );
            for ( std::size_t i = 0; i < profiles.size(); ++i )
                y[i] = ( radial_bin_sel_ < (int)profiles[i].size() ) ? profiles[i][(std::size_t)radial_bin_sel_] : 0.0;
            ImPlot::PlotLine( "bin", times.data(), y.data(), (int)y.size() );
            ImPlot::EndPlot();
        }
    }
}

void AnalysisWindow::renderMode( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return;

    ImGui::TextUnformatted( "Add a mode-projection track" );
    if ( ctx.matrices.count() > 0 ) {
        mode_matrix_ = std::clamp( mode_matrix_, 0, ctx.matrices.count() - 1 );
        if ( ImGui::BeginCombo( "Matrix##mode_add", ctx.matrices[mode_matrix_].label.c_str() ) ) {
            for ( int i = 0; i < ctx.matrices.count(); ++i ) {
                const bool sel = ( i == mode_matrix_ );
                if ( ImGui::Selectable( ctx.matrices[i].label.c_str(), sel ) ) mode_matrix_ = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }
    ImGui::InputText( "Reference file##mode", mode_ref_, sizeof( mode_ref_ ) );
    ImGui::SameLine();
    ImGui::TextDisabled( "(PHOENIX matrix .txt/.npy/.ash)" );
    ImGui::InputText( "Tag##mode", mode_tag_, sizeof( mode_tag_ ) );
    const bool can_add = ctx.matrices.count() > 0 && mode_ref_[0] != '\0';
    if ( !can_add ) ImGui::BeginDisabled();
    if ( ImGui::Button( "Add mode track" ) ) {
        PHOENIX::Analysis::ModeTrackSpec spec;
        spec.matrix         = ctx.matrices[mode_matrix_].name;
        spec.reference_file = mode_ref_;
        spec.tag            = mode_tag_[0] ? std::string( mode_tag_ )
                                           : ( "mode" + std::to_string( eng->modeCount() + 1 ) );
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        mode_selected_ = eng->addMode( spec );
    }
    if ( !can_add ) ImGui::EndDisabled();

    if ( eng->modeCount() == 0 ) {
        ImGui::TextDisabled( "No mode tracks. Add one above, or pass `--trackMode ...` at launch." );
        return;
    }

    ImGui::Separator();
    mode_selected_ = std::clamp( mode_selected_, 0, eng->modeCount() - 1 );
    if ( ImGui::BeginListBox( "##mode_list", ImVec2( -1.f, 80.f ) ) ) {
        for ( int i = 0; i < eng->modeCount(); ++i ) {
            PHOENIX::Analysis::ModeSeriesView v;
            if ( !eng->modeAt( i, v ) ) continue;
            std::string label = v.matrix + "  [" + ( v.tag.empty() ? "?" : v.tag ) + "]";
            if ( !v.has_reference ) label += "  (reference missing)";
            const bool sel = ( i == mode_selected_ );
            if ( ImGui::Selectable( label.c_str(), sel ) ) mode_selected_ = i;
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndListBox();
    }

    std::vector<double> times, pop, abs_overlap;
    bool has_ref = false;
    {
        auto lk = ctx.solver_ctl.displayLock();
        PHOENIX::Analysis::ModeSeriesView v;
        if ( !eng->modeAt( mode_selected_, v ) || !v.times ) return;
        has_ref = v.has_reference;
        tailFloats( *v.times, kMaxPlotSamples, times );
        if ( v.pop ) tailFloats( *v.pop, kMaxPlotSamples, pop );
        if ( v.abs_overlap ) tailFloats( *v.abs_overlap, kMaxPlotSamples, abs_overlap );
    }
    if ( times.empty() ) { ImGui::TextDisabled( "No samples yet." ); return; }
    if ( !has_ref ) { ImGui::TextColored( ImVec4( 1.f, 0.6f, 0.2f, 1.f ), "Reference file could not be loaded." ); }

    if ( ImPlot::BeginPlot( "##mode_plot", ImVec2( -1.f, -1.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)" );
        ImPlot::SetupAxis( ImAxis_Y1, "Overlap / population" );
        const int n = (int)std::min( { times.size(), pop.size(), abs_overlap.size() } );
        if ( n >= 1 ) {
            ImPlot::PlotLine( "|overlap|", times.data(), abs_overlap.data(), n );
            ImPlot::PlotLine( "population", times.data(), pop.data(), n );
        }
        ImPlot::EndPlot();
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
