#ifdef SFML_RENDER

#include "gui/windows/parameters_window.hpp"

#include <algorithm>
#include <cstring>
#include <variant>
#include "imgui.h"
#include "compute/device.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"
#include "backend/backend.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {
bool isAdaptiveSolver( const std::string& iterator ) {
    const auto solvers = SolverFactory::available_solvers();
    const auto it = solvers.find( iterator );
    return it != solvers.end() && it->second.is_adaptive;
}

// History-matrix keys live in their own window (History Matrix); the Parameters
// window must skip them or they would be edited in two places at once.
bool isHistoryKey( const char* cli_key ) {
    static const char* kKeys[] = {
        "--historyMatrix", "--historyStartTime", "--historyEndTime", "--historyInterval",
        "--historyEvery", "--historySubsample", "--historyStartX", "--historyStartY",
        "--historyEndX", "--historyEndY", "--historyTime",
    };
    if ( !cli_key ) return false;
    for ( const char* k : kKeys )
        if ( std::strcmp( cli_key, k ) == 0 ) return true;
    return false;
}
} // namespace

void ParametersWindow::captureDefaults( SystemParameters& sys ) {
    saved_defaults_.clear();
    for ( const auto& d : ParameterRegistry::all() )
        if ( d.runtime_updatable && d.get )
            saved_defaults_.emplace( d.display_name, d.get( sys ) );
}

void ParametersWindow::renderParamLabel( const ParameterDescriptor& d ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( d.display_name );
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys = ctx.system();

    ImGui::SetNextWindowSize( ImVec2( 380, 580 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Parameters", &open );

    // "Revert to Default" restores the values captured the first time the window
    // opened (i.e. the CLI defaults — they are baked in, not persisted).
    if ( saved_defaults_.empty() )
        captureDefaults( sys );

    const auto* dt_sched_desc = ParameterRegistry::findParameter( "--dt-adaptive" );
    if ( !schedule_synced_ && dt_sched_desc && dt_sched_desc->get ) {
        const ParamValue cur = dt_sched_desc->get( sys );
        if ( auto* s = std::get_if<std::string>( &cur ) )
            schedule_edit_ = decodeDtSchedule( *s );
        schedule_synced_ = true;
    }

    ParamCategory current_cat = static_cast<ParamCategory>( -1 );
    bool section_open = false;
    bool any_invalid = false;

    // In Setup mode the run does not exist yet, so "can this be applied to a
    // live solver?" is the wrong question — the only one that matters is whether
    // the registry can write it at all. That is what unlocks --precision,
    // --backend, --gpu, --iterator and --seed for pre-launch editing without a
    // single registry change. See editableIn() in gui/core/parameter_registry.hpp.
    const ParamEditContext edit_ctx = ctx.paramEditContext();

    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !editableIn( d, edit_ctx ) ) continue;
        if ( d.cpu_only ) continue;
        // Launch directives (-start) say how the process was started, not what
        // to simulate. They only have a setter so the CLI can parse them, which
        // in Setup mode would otherwise surface them here as editable rows.
        if ( d.launch_directive ) continue;
        // History-matrix keys are edited in the dedicated History Matrix window.
        if ( isHistoryKey( d.cli_key ) ) continue;

        if ( d.category != current_cat ) {
            if ( section_open ) ImGui::Separator();
            current_cat = d.category;
            section_open = ImGui::CollapsingHeader( categoryTitle( d.category ) );
        }
        if ( !section_open ) continue;

        // Adaptive-dependent fields only make sense while adaptive stepping is on.
        if ( !sys.use_adaptive_timestep &&
             ( std::strcmp( d.cli_key, "--rkvdt" ) == 0 || std::strcmp( d.cli_key, "--tol" ) == 0 ) )
            continue;

        if ( std::strcmp( d.cli_key, "--iterator" ) == 0 ) {
            renderParamLabel( d );
            ImGui::SameLine();
            renderIteratorCombo( ctx, d );
            continue;
        }
        if ( std::strcmp( d.cli_key, "--gpu" ) == 0 ) {
            renderParamLabel( d );
            ImGui::SameLine();
            renderDeviceCombo( ctx, d );
            continue;
        }
        if ( std::strcmp( d.cli_key, "--backend" ) == 0 ) {
            renderParamLabel( d );
            ImGui::SameLine();
            renderBackendCombo( ctx, d );
            continue;
        }
        if ( std::strcmp( d.cli_key, "--rngEngine" ) == 0 ) {
            renderParamLabel( d );
            ImGui::SameLine();
            renderRngEngineCombo( ctx, d );
            continue;
        }
        if ( std::strcmp( d.cli_key, "--noiseType" ) == 0 ) {
            renderParamLabel( d );
            ImGui::SameLine();
            const bool noise_off = sys.p.stochastic_amplitude == 0.0;
            if ( noise_off ) ImGui::BeginDisabled();
            renderNoiseTypeCombo( ctx, d );
            if ( noise_off ) ImGui::EndDisabled();
            continue;
        }
        if ( std::strcmp( d.cli_key, "--dt-adaptive" ) == 0 ) {
            renderDtScheduleEditor( ctx, d );
            continue;
        }

        // The seed only matters while noise is active (or the initial state is random);
        // the perlin correlation length only matters while perlin noise is selected.
        const bool seed_disabled = std::strcmp( d.cli_key, "--seed" ) == 0 &&
                                   sys.p.stochastic_amplitude == 0.0 &&
                                   !sys.randomly_initialize_system;
        const bool corr_disabled = std::strcmp( d.cli_key, "--noiseCorrLength" ) == 0 &&
                                   ( sys.p.stochastic_amplitude == 0.0 || sys.noise_type != "perlin" );
        // The amplitude only matters once the Imaginary Time checkbox is on.
        const bool imag_disabled = std::strcmp( d.cli_key, "--imagTime" ) == 0 &&
                                   !sys.use_imaginary_time;

        renderParamLabel( d );
        ImGui::SameLine();
        if ( seed_disabled || corr_disabled || imag_disabled ) ImGui::BeginDisabled();

        std::optional<ParamValue> newval;
        {
            bool invalid = false;
            newval = editParameterValue( d, sys, invalid );
            if ( newval ) {
                if ( d.requires_restart && edit_ctx == ParamEditContext::Running ) {
                    // Mid-run: cannot be applied, so say so instead of pretending.
                    pending_restart_ = { d.display_name, paramValueToString( *newval ) };
                } else if ( edit_ctx == ParamEditContext::Setup ) {
                    // Pre-launch there is nothing to restart and nothing to pause;
                    // the value is simply what the next launch is built from.
                    d.set( sys, *newval );
                } else {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    d.set( sys, *newval );
                    // Debounced: rapid edits / slider drags coalesce into a
                    // single re-bake + recompile + graph re-capture.
                    ctx.solver_ctl.markParametersDirtyDebounced();
                    // The seed lives in SystemParameters and has just been set;
                    // re-seeding the device RNG is only meaningful when one
                    // exists. Without a solver the new seed is simply picked up
                    // when the RNG is first created. (Always taken today.)
                    if ( std::strcmp( d.cli_key, "--seed" ) == 0 && ctx.hasSolver() )
                        ctx.solver().reseedRandomNumberGenerator( sys.random_seed );
                    // Turning the stochastic amplitude off must also clear the
                    // RNG noise buffer, or the last generated noise field stays
                    // in the matrix a later re-enable would read.
                    if ( std::strcmp( d.cli_key, "--dw" ) == 0 && ctx.hasSolver() ) {
                        if ( auto* amp = std::get_if<Type::real>( &*newval ); amp && *amp == 0.0 )
                            ctx.solver().clearRandomNumberBuffer();
                    }
                    ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key,
                                                  paramValueToString( *newval ),
                                                  sys.iteration, sys.p.t );
                }
            } else if ( invalid ) {
                any_invalid = true;
            }
        }

        if ( seed_disabled || corr_disabled || imag_disabled ) ImGui::EndDisabled();

        // Adaptive timestep mismatch: toast on the toggle, plus a persistent
        // inline warning while the state stays mismatched (covers config/timeline too).
        if ( std::strcmp( d.cli_key, "-adaptive" ) == 0 ) {
            const bool mismatch = sys.use_adaptive_timestep && !isAdaptiveSolver( sys.iterator );
            if ( mismatch && newval && std::holds_alternative<bool>( *newval ) && std::get<bool>( *newval ) )
                ctx.notifications.push( NotificationLevel::Warning, "Adaptive timestep",
                                        sys.iterator + " does not support variable timestep - a fixed dt will be used." );
            if ( mismatch )
                ImGui::TextColored( ImVec4( 0.95f, 0.60f, 0.20f, 1.f ),
                                    "Selected solver uses a fixed timestep." );
        }
    }

    if ( section_open ) ImGui::Separator();

    if ( any_invalid )
        ImGui::TextColored( ImVec4( 0.90f, 0.35f, 0.35f, 1.f ),
                            "Invalid value \xe2\x80\x94 correct it to apply." );

    if ( ImGui::Button( "Save as Default" ) )
        captureDefaults( sys );
    ImGui::SameLine();
    if ( ImGui::Button( "Revert to Default" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.runtime_updatable || d.requires_restart || !d.set ) continue;
            const auto it = saved_defaults_.find( d.display_name );
            if ( it != saved_defaults_.end() ) d.set( sys, it->second );
        }
        ctx.solver_ctl.markParametersDirty();
        schedule_synced_ = false; // re-read the schedule on the next frame
    }

    renderRestartPopup();

    endWindow();
}

void ParametersWindow::applyRestartParam( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v ) {
    if ( ctx.paramEditContext() == ParamEditContext::Running ) {
        pending_restart_ = { d.display_name, paramValueToString( v ) };
        return;
    }
    if ( d.set ) d.set( ctx.system(), v );
}

void ParametersWindow::renderIteratorCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const auto solvers = SolverFactory::available_solvers(); // sorted by key
    std::vector<std::string> keys;
    for ( const auto& entry : solvers ) keys.push_back( entry.first );

    int sel = -1;
    for ( int i = 0; i < (int)keys.size(); ++i )
        if ( keys[i] == sys.iterator ) { sel = i; break; }

    std::vector<const char*> names;
    for ( auto& k : keys ) names.push_back( k.c_str() );

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, names.data(), (int)names.size() ) ) {
        if ( sel >= 0 && keys[sel] != sys.iterator )
            applyRestartParam( ctx, d, ParamValue{ keys[sel] } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderBackendCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    // Compile-time-activated backends, straight from BackendRegistry::all() --
    // so a build with -DPHOENIX_BACKEND_VULKAN=ON lists Vulkan here with no GUI
    // change at all. Any change requires a restart (matching --iterator/--gpu).
    const auto& backends = BackendRegistry::all();
    std::vector<std::string> labels;
    for ( const auto& b : backends )
        labels.push_back( std::string( b.name ) + " (" + BackendRegistry::precisionString( b ) + ")" );
    std::vector<const char*> items;
    for ( auto& s : labels ) items.push_back( s.c_str() );

    int sel = 0;
    for ( int i = 0; i < (int)backends.size(); ++i )
        if ( backends[i].name == sys.backend ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, items.data(), (int)items.size() ) ) {
        if ( sel >= 0 && backends[sel].name != sys.backend )
            applyRestartParam( ctx, d, ParamValue{ std::string( backends[sel].name ) } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderRngEngineCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    // Whatever the ACTIVE backend can actually build — so Vulkan does not offer
    // curand, which it has no way to construct. Same list the --rngEngine
    // validator uses, so the GUI cannot present a choice the CLI would reject.
    const auto& engines = BackendRegistry::rngEnginesFor( sys.backend );
    const int   n       = (int)engines.size();
    int         sel     = 0;
    for ( int i = 0; i < n; ++i )
        if ( sys.rng_engine == engines[i] ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, engines.data(), n ) ) {
        const std::string chosen = engines[sel];
        if ( chosen != sys.rng_engine ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            // Solver::setRngEngine writes system.rng_engine and then rebuilds the
            // device RNG from it. With no solver only the first half applies —
            // the RNG is built from system.rng_engine when the solver is created.
            // (The solver always exists today, so this takes the first branch.)
            if ( ctx.hasSolver() )
                ctx.solver().setRngEngine( chosen );
            else
                sys.rng_engine = chosen;
            ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, chosen,
                                          sys.iteration, sys.p.t );
        }
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderNoiseTypeCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    static const char* values[] = { "gauss", "random", "perlin" };
    static const char* labels[] = { "Gauss", "Random", "Perlin" };
    const int          n        = (int)( sizeof( values ) / sizeof( values[0] ) );
    int                sel      = 0;
    for ( int i = 0; i < n; ++i )
        if ( sys.noise_type == values[i] ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, labels, n ) ) {
        const std::string chosen = values[sel];
        if ( chosen != sys.noise_type ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            d.set( sys, ParamValue{ chosen } );
            ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, chosen,
                                          sys.iteration, sys.p.t );
        }
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

void ParametersWindow::renderDeviceCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    // The SELECTED backend's devices, not CUDA's. Under --backend vulkan this
    // lists what the Vulkan loader sees, which may be a different set and a
    // different order than CUDA's.
    const int n = Compute::Device::count( sys.backend );
    const int cur = sys.cuda_device;

    ImGui::SetNextItemWidth( -1.f );
    if ( n <= 0 ) {
        ImGui::BeginDisabled();
        ImGui::TextUnformatted( ( "No " + sys.backend + " devices" ).c_str() );
        ImGui::EndDisabled();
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
            applyRestartParam( ctx, d, ParamValue{ sel } );
    }
    if ( sel >= 0 && sel < n && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", Compute::Device::info( sys.backend, sel ).description.c_str() );
}

void ParametersWindow::renderDtScheduleEditor( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    ImGui::TextDisabled( "dt schedule: trigger time (ps) -> dt (ps)" );
    ImGui::SameLine();
    if ( ImGui::SmallButton( "Load##sched" ) ) {
        if ( d.get ) {
            const ParamValue cur = d.get( sys );
            if ( auto* s = std::get_if<std::string>( &cur ) )
                schedule_edit_ = decodeDtSchedule( *s );
        }
    }
    ImGui::SameLine();
    if ( ImGui::SmallButton( "Clear##sched" ) )
        schedule_edit_.clear();

    std::vector<size_t> to_erase;
    bool changed = false;
    for ( size_t i = 0; i < schedule_edit_.size(); ++i ) {
        ImGui::PushID( (int)i );
        double t = (double)schedule_edit_[i].first;
        double dt = (double)schedule_edit_[i].second;
        ImGui::SetNextItemWidth( 75.f );
        const bool t_ch = ImGui::InputDouble( "t##sched", &t, 0.0, 0.0, "%.5g",
                                              ImGuiInputTextFlags_EnterReturnsTrue );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 75.f );
        const bool dt_ch = ImGui::InputDouble( "dt##sched", &dt, 0.0, 0.0, "%.5g",
                                               ImGuiInputTextFlags_EnterReturnsTrue );
        ImGui::SameLine();
        if ( ImGui::SmallButton( "\xc3\x97##sched" ) ) to_erase.push_back( i );
        if ( t_ch || dt_ch ) {
            schedule_edit_[i].first = (Type::real)t;
            schedule_edit_[i].second = (Type::real)dt;
            changed = true;
        }
        ImGui::PopID();
    }
    for ( size_t i = to_erase.size(); i-- > 0; )
        schedule_edit_.erase( schedule_edit_.begin() + to_erase[i] );
    if ( !to_erase.empty() ) changed = true;

    if ( ImGui::SmallButton( "Add row##sched" ) ) {
        schedule_edit_.emplace_back( 0.0, 0.0 );
        changed = true;
    }

    if ( changed ) {
        std::sort( schedule_edit_.begin(), schedule_edit_.end(),
                   []( const auto& a, const auto& b ) { return a.first < b.first; } );
        ScopedSolverPause pause( ctx.solver_ctl );
        if ( d.set ) d.set( sys, ParamValue{ encodeDtSchedule( schedule_edit_ ) } );
        ctx.solver_ctl.markParametersDirty();
    }
}

void ParametersWindow::renderRestartPopup() {
    if ( pending_restart_ ) {
        restart_msg_ = pending_restart_->first + " (" + pending_restart_->second + ")";
        pending_restart_ = std::nullopt;
        ImGui::OpenPopup( "Requires Restart##params" );
    }
    renderMessageBox( "Requires Restart##params",
                      ( restart_msg_ + " cannot be changed during a running simulation.\n"
                        "Restart PHOENIX with the matching CLI argument to apply it." ).c_str() );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
