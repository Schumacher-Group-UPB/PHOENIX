#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "imgui.h"

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver_factory.hpp"
#include "system/definition/system_catalog.hpp"
#include "system/system_parameters.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Write a registry parameter in SETUP edit context: no solver exists, so there
// is nothing to pause and nothing to mark dirty — the value is simply what the
// next launch will be built from. Everything routed through here has a setter
// (editableIn's Setup rule), so the null check is belt and braces.
void setInSetup( SystemParameters& sys, const ParameterDescriptor& d, const ParamValue& v ) {
    if ( d.set ) d.set( sys, v );
}

// Split a staged "a b" value into its two halves (empty -> both empty).
void splitPair( const std::string& v, std::string& a, std::string& b ) {
    std::istringstream iss( v );
    iss >> a >> b;
}

// Two integer inputs backing one two-value staged flag (--N).
// With omit_if_zero, "0 0" clears the staged value so the flag is not emitted.
bool stagedInt2Row( const char* label, const char* key, const char* hint,
                    std::map<std::string, std::string>& staged, bool omit_if_zero ) {
    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    int a = 0, b = 0;
    try { a = std::stoi( a_s ); } catch ( ... ) {}
    try { b = std::stoi( b_s ); } catch ( ... ) {}

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( 100.f );
    const std::string id_a = std::string( "##setup_" ) + key + "_a";
    const std::string id_b = std::string( "##setup_" ) + key + "_b";
    bool changed = false;
    if ( ImGui::InputInt( id_a.c_str(), &a, 0 ) ) changed = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::InputInt( id_b.c_str(), &b, 0 ) ) changed = true;
    if ( changed ) {
        if ( omit_if_zero && a == 0 && b == 0 )
            value.clear();
        else
            value = std::to_string( a ) + " " + std::to_string( b );
    }
    if ( hint ) attachTooltip( "%s", hint );
    return changed;
}

// Two real inputs backing one two-value staged flag (--L).
bool stagedReal2Row( const char* label, const char* key, const char* hint,
                     std::map<std::string, std::string>& staged ) {
    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    double a = 0, b = 0;
    try { a = std::stod( a_s ); } catch ( ... ) {}
    try { b = std::stod( b_s ); } catch ( ... ) {}

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( 100.f );
    const std::string id_a = std::string( "##setup_" ) + key + "_a";
    const std::string id_b = std::string( "##setup_" ) + key + "_b";
    bool changed = false;
    if ( ImGui::InputDouble( id_a.c_str(), &a, 0.0, 0.0, "%.6g" ) ) changed = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::InputDouble( id_b.c_str(), &b, 0.0, 0.0, "%.6g" ) ) changed = true;
    if ( changed ) {
        char abuf[32], bbuf[32];
        std::snprintf( abuf, sizeof( abuf ), "%g", a );
        std::snprintf( bbuf, sizeof( bbuf ), "%g", b );
        value = std::string( abuf ) + " " + std::string( bbuf );
    }
    if ( hint ) attachTooltip( "%s", hint );
    return changed;
}

// Two combos backing one two-value staged flag (--boundary).
bool stagedCombo2Row( const char* label, const char* key, const char* hint,
                      std::map<std::string, std::string>& staged ) {
    static const char* kNames[] = { "zero", "periodic" };
    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    int a = ( a_s == "periodic" ) ? 1 : 0;
    int b = ( b_s == "periodic" ) ? 1 : 0;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    const std::string id_a = std::string( "##setup_" ) + key + "_a";
    const std::string id_b = std::string( "##setup_" ) + key + "_b";
    const SegmentItem items[] = { { "zero", Theme::accent() }, { "periodic", Theme::accent() } };
    bool changed = false;
    if ( segmentedSingle( id_a.c_str(), items, 2, a ) ) changed = true;
    ImGui::SameLine();
    if ( segmentedSingle( id_b.c_str(), items, 2, b ) ) changed = true;
    if ( changed )
        value = std::string( kNames[a] ) + " " + std::string( kNames[b] );
    if ( hint ) attachTooltip( "%s", hint );
    return changed;
}

// One staged structural FLAG ("true" emits it, anything else omits it).
void stagedFlagRow( const char* label, const char* key, const char* hint,
                    std::map<std::string, std::string>& staged ) {
    std::string& value = staged[key];
    bool         on    = ( value == "true" || value == "1" || value == "on" || value == "yes" );

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    const std::string id = std::string( "##setup_" ) + key;
    if ( switchControl( id.c_str(), on ) )
        value = on ? "true" : "false";
    if ( hint ) attachTooltip( "%s", hint );
}

// The `--solver` staged value is a single token string (scheme + optional
// keywords). The Setup window edits it as discrete widgets, so split it into
// its parts, render, and rebuild when anything changes.
struct StagedSolver {
    std::string scheme;
    std::string mode = "sequential";
    bool        adaptive = false;
    int         blocksize = 0; ///< 0 = auto (fit probe / tuner)
    int         sub_c = 0, sub_r = 0;   ///< 0 0 = auto
    int         tile_c = 0, tile_r = 0; ///< 0 0 = auto
};

StagedSolver parseStagedSolver( const std::string& value ) {
    StagedSolver s;
    std::vector<std::string> tok;
    {
        std::istringstream iss( value );
        std::string w;
        while ( iss >> w ) tok.push_back( w );
    }
    std::size_t i = 0;
    if ( i < tok.size() ) s.scheme = tok[i++];
    for ( ; i < tok.size(); ++i ) {
        const std::string& t = tok[i];
        if ( t == "adaptive" ) s.adaptive = true;
        else if ( t == "sequential" || t == "seq" ) s.mode = "sequential";
        else if ( t == "fused" ) s.mode = "fused";
        else if ( t == "auto" ) s.mode = "auto";
        else if ( t == "blocksize" && i + 1 < tok.size() ) s.blocksize = std::atoi( tok[++i].c_str() );
        else if ( t == "subgrid" && i + 2 < tok.size() ) { s.sub_c = std::atoi( tok[++i].c_str() ); s.sub_r = std::atoi( tok[++i].c_str() ); }
        else if ( t == "tile" && i + 2 < tok.size() ) { s.tile_c = std::atoi( tok[++i].c_str() ); s.tile_r = std::atoi( tok[++i].c_str() ); }
    }
    return s;
}

std::string buildStagedSolver( const StagedSolver& s ) {
    std::string v = s.scheme.empty() ? "RK4" : s.scheme;
    if ( s.mode != "sequential" ) v += " " + s.mode;
    if ( s.adaptive ) v += " adaptive";
    if ( s.blocksize > 0 ) v += " blocksize " + std::to_string( s.blocksize );
    if ( s.sub_c > 0 && s.sub_r > 0 ) v += " subgrid " + std::to_string( s.sub_c ) + " " + std::to_string( s.sub_r );
    if ( s.tile_c > 0 && s.tile_r > 0 ) v += " tile " + std::to_string( s.tile_c ) + " " + std::to_string( s.tile_r );
    return v;
}

bool solverIsAdaptive( const std::string& scheme ) {
    const auto solvers = SolverFactory::available_solvers();
    const auto it = solvers.find( scheme );
    return it != solvers.end() && it->second.is_adaptive;
}

// Solver section: scheme, execution mode, adaptive and the launch shape
// (blocksize / subgrid / fused tile), all folded into the staged `--solver` line.
void stagedSolverSection( GuiContext& ctx ) {
    std::string& value = ctx.setup.staged["--solver"];
    StagedSolver s     = parseStagedSolver( value );
    bool changed       = false;

    {
        std::vector<std::string> schemes;
        for ( const auto& e : SolverFactory::available_solvers() ) schemes.push_back( e.first );
        if ( s.scheme.empty() && !schemes.empty() ) s.scheme = schemes.front();
        int sel = 0;
        for ( int i = 0; i < (int)schemes.size(); ++i )
            if ( schemes[i] == s.scheme ) { sel = i; break; }
        std::vector<const char*> items;
        for ( auto& x : schemes ) items.push_back( x.c_str() );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Scheme" );
        ImGui::SameLine( 150.f );
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::Combo( "##setup_solver_scheme", &sel, items.data(), (int)items.size() ) && !schemes.empty() ) {
            s.scheme = schemes[(std::size_t)sel];
            changed  = true;
        }
        attachTooltip( "Time-stepping scheme. Adaptive schemes additionally offer the 'adaptive' keyword." );
    }

    {
        static const char* kModes[] = { "sequential", "fused", "auto" };
        int mode = s.mode == "fused" ? 1 : ( s.mode == "auto" ? 2 : 0 );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Execution" );
        ImGui::SameLine( 150.f );
        const SegmentItem items[] = { { kModes[0], Theme::accent() },
                                      { kModes[1], Theme::accent() },
                                      { kModes[2], Theme::accent() } };
        if ( segmentedSingle( "##setup_solver_mode", items, 3, mode ) ) {
            s.mode  = kModes[mode];
            changed = true;
        }
        attachTooltip( "sequential: global-intermediate path.\n"
                       "fused: dependent RK stages run in one tiled kernel per subgrid.\n"
                       "auto: with --autotune, measure fused vs sequential and pick the faster." );
    }

    if ( solverIsAdaptive( s.scheme ) ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Adaptive dt" );
        ImGui::SameLine( 150.f );
        if ( switchControl( "##setup_solver_adaptive", s.adaptive ) ) changed = true;
        attachTooltip( "Use the embedded error estimate's variable timestep." );
    } else if ( s.adaptive ) {
        // The scheme was switched to a fixed-step one while adaptive stayed on.
        s.adaptive = false;
        changed    = true;
    }

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Block size" );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( 140.f );
    if ( ImGui::InputInt( "##setup_solver_bs", &s.blocksize, 0, 0 ) ) {
        s.blocksize = std::clamp( s.blocksize, 0, 1024 );
        changed     = true;
    }
    attachTooltip( "Threads per kernel block. 0 = auto (shared-memory fit probe, or --autotune)." );

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Subgrids" );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::InputInt( "##setup_solver_sgc", &s.sub_c, 0, 0 ) ) { s.sub_c = std::max( 0, s.sub_c ); changed = true; }
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::InputInt( "##setup_solver_sgr", &s.sub_r, 0, 0 ) ) { s.sub_r = std::max( 0, s.sub_r ); changed = true; }
    attachTooltip( "Split the main grid into C x R subgrids (both must divide the grid).\n"
                   "0 0 = auto. Fused/auto runs default to 1x1 because the fused kernel\n"
                   "tiles internally already; a split there only adds halo work." );

    const bool fused_mode = ( s.mode == "fused" || s.mode == "auto" );
    {
        ScopedDisabled lock( !fused_mode );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Fused tile" );
        ImGui::SameLine( 150.f );
        ImGui::SetNextItemWidth( 100.f );
        if ( ImGui::InputInt( "##setup_solver_tc", &s.tile_c, 0, 0 ) ) { s.tile_c = std::max( 0, s.tile_c ); changed = true; }
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 100.f );
        if ( ImGui::InputInt( "##setup_solver_tr", &s.tile_r, 0, 0 ) ) { s.tile_r = std::max( 0, s.tile_r ); changed = true; }
        attachTooltip( "Interior tile (cells) of the fused kernel. 0 0 = auto (fit probe / --autotune).\n"
                       "Only used by fused/auto execution." );
    }

    if ( changed ) value = buildStagedSolver( s );
}

// Combo over a list of strings, applied through a registry setter.
void registryStringCombo( const char* label, GuiContext& ctx, const char* cli_key,
                          const std::vector<std::string>& values,
                          const std::vector<std::string>& labels,
                          const std::string&              current ) {
    const ParameterDescriptor* d = ParameterRegistry::findParameter( cli_key );
    if ( !d ) return;

    std::vector<const char*> items;
    for ( const auto& s : labels ) items.push_back( s.c_str() );

    int sel = 0;
    for ( int i = 0; i < (int)values.size(); ++i )
        if ( values[i] == current ) { sel = i; break; }

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##setup_" ) + cli_key;
    if ( ImGui::Combo( id.c_str(), &sel, items.data(), (int)items.size() ) ) {
        if ( sel >= 0 && sel < (int)values.size() && values[sel] != current )
            setInSetup( ctx.system(), *d, ParamValue{ values[sel] } );
    }
    if ( d->tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d->tooltip );
}

} // namespace

void SetupWindow::setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings ) {
    report_ok_       = ok;
    report_errors_   = std::move( errors );
    report_warnings_ = std::move( warnings );
    have_report_     = true;
}

void SetupWindow::render( GuiContext& ctx ) {
    ImGui::SetNextWindowSize( ImVec2( 460, 640 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    // Never renamed: users' imgui.ini dock layouts reference this id.
    beginWindow( ctx, "Setup##setup", nullptr );

    auto& sys = ctx.system();
    ctx.setup.ensureSeeded( sys );

    // The menu's "Load Project..." folds into this window: bring the Project tab
    // up (after a stop if the user was running).
    const int force_tab        = ctx.goto_setup_project_tab ? 1 : -1;
    ctx.goto_setup_project_tab = false;

    // A finished run's results are still on screen (frozen panels, plots,
    // tracked series). Say so, because the Setup window reappearing otherwise
    // reads like the run was discarded.
    if ( ctx.session && ctx.session->state() == SimulationSession::State::Finished ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::success() );
        ImGui::TextWrapped( "The previous run finished. Its panels, plots and tracked series are kept as "
                            "results; launching again replaces them." );
        ImGui::PopStyleColor();
        ImGui::Separator();
    }

    // Two tabs: Configure (system, workspace, grid, device, solver and launch
    // inline sections) and Project (import + additive export-at-end). The
    // Project tab can be force-selected from the menu / a boot --project import
    // via tabBar()'s force index.
    tabBar( ctx, "##setup_tabs", tabs( ctx ), force_tab );

    endWindow();
}

std::vector<TabPage> SetupWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Configure", [this]( GuiContext& c ) { renderConfigureTab( c ); } },
        { "Project", [this]( GuiContext& c ) { renderProjectTab( c ); } },
    };
}

void SetupWindow::renderConfigureTab( GuiContext& ctx ) {
    // --- group bodies (moved verbatim from the former section renderers) ------
    auto body_system = [&]() {
    System::SystemCatalog& cat     = ctx.catalog;
    const auto&            entries = cat.entries();

    // Resolve the staged selection to a combo index; fall back to the active
    // system (which the catalogue always lists), then to the first entry.
    int sel = cat.indexOf( ctx.setup.selected_system );
    if ( sel < 0 ) sel = cat.indexOf( ctx.system().system_name );
    if ( sel < 0 ) sel = 0;

    std::vector<std::string> labels;
    labels.reserve( entries.size() );
    for ( const auto& e : entries ) {
        std::string l = e.label;
        if ( e.builtin ) l += "  (built-in)";
        else             l += "  (" + e.path + ")";
        labels.push_back( std::move( l ) );
    }
    std::vector<const char*> items;
    for ( auto& l : labels ) items.push_back( l.c_str() );

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "System" );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( -110.f );
    if ( ImGui::Combo( "##setup_system", &sel, items.data(), (int)items.size() ) ) {
        if ( sel >= 0 && sel < (int)entries.size() ) {
            ctx.setup.selected_system = entries[(std::size_t)sel].selection;
            ctx.setup.system_error.clear();
        }
    }
    attachTooltip( "The equation system this run solves. Choosing a different system\n"
                   "stages a relaunch; the new system starts from its declared defaults." );

    ImGui::SameLine();
    if ( ghostButton( "Load file...##setup_system_load", ImVec2( 100.f, 0.f ) ) ) {
        const std::string picked = pickSystemOpenPath( ctx.system().filehandler.workspacePath );
        if ( !picked.empty() ) {
            std::string err;
            if ( cat.addFile( picked, err ) ) {
                ctx.setup.selected_system = picked;
                ctx.setup.system_error.clear();
            } else {
                ctx.setup.system_error = err;
                ctx.notifications.push( NotificationLevel::Error, "System load failed", err );
            }
        }
    }

    const std::string active     = ctx.system().system_name;
    const std::string staged     = ctx.setup.selected_system;
    const int         staged_idx = cat.indexOf( staged );

    // `cat.addFile()` above may have reallocated the catalogue's vector, so
    // `entries` (bound before the button) must not be used past it. Re-fetch
    // through `cat.entries()` here.
    if ( staged_idx >= 0 && !cat.entries()[(std::size_t)staged_idx].valid ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::danger() );
        ImGui::TextWrapped( "%s", cat.entries()[(std::size_t)staged_idx].error.c_str() );
        ImGui::PopStyleColor();
    }
    if ( !ctx.setup.system_error.empty() ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::danger() );
        ImGui::TextWrapped( "%s", ctx.setup.system_error.c_str() );
        ImGui::PopStyleColor();
    }

    if ( staged_idx >= 0 && !staged.empty() && staged != active ) {
        ImGui::TextDisabled( "Active: %s", active.c_str() );
        ImGui::SameLine();
        if ( accentButton( "Switch system##setup_system_switch", ImVec2( 130.f, 0.f ) ) ) {
            ctx.pending_launch = composeSystemSwitchRunstring( ctx.system(), staged, ctx.setup.staged );
            have_report_       = false;
        }
        attachTooltip( "Launch the next run with the selected system. System-specific\n"
                       "parameters and envelopes reset to the new system's defaults." );
    } else {
        ImGui::TextDisabled( "Active system: %s", active.c_str() );
    }
    };

    auto body_workspace = [&]() {
    auto& sys = ctx.system();

    if ( !workspace_synced_ ) {
        std::strncpy( workspace_buf_, sys.filehandler.workspacePath.c_str(), sizeof( workspace_buf_ ) - 1 );
        workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
        workspace_synced_                            = true;
    }

    // Committing the edit: normalise the trailing separator the way
    // FileHandler::init does, and move BOTH paths. outputPath may legitimately
    // be moved here because no run exists yet — initializeSolver() gives the
    // launch its own <workspace>/run_NNN/ afterwards.
    const auto commit = [&]() {
        std::string p( workspace_buf_ );
        if ( p.empty() ) p = "data";
        if ( p.back() != '/' && p.back() != '\\' ) p += "/";
        sys.filehandler.workspacePath = p;
        sys.filehandler.outputPath    = p;
        std::strncpy( workspace_buf_, p.c_str(), sizeof( workspace_buf_ ) - 1 );
        workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
    };

    ImGui::SetNextItemWidth( -110.f );
    if ( ImGui::InputText( "##setup_workspace", workspace_buf_, sizeof( workspace_buf_ ),
                           ImGuiInputTextFlags_EnterReturnsTrue ) )
        commit();
    attachTooltip( "Everything this session writes lives under this folder (--path).\n"
                   "Each launch gets its own run_NNN/ subfolder; saved layouts and\n"
                   "configs stay at the workspace root." );

    ImGui::SameLine();
    if ( ghostButton( "Browse...##setup_ws", ImVec2( 100.f, 0.f ) ) ) {
        const std::string picked = pickDirectoryPath( sys.filehandler.workspacePath );
        if ( !picked.empty() ) {
            std::strncpy( workspace_buf_, picked.c_str(), sizeof( workspace_buf_ ) - 1 );
            workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
            commit();
        }
    }

    ImGui::TextDisabled( "Run output: %srun_NNN/", sys.filehandler.workspacePath.c_str() );
    };

    auto body_grid = [&]() {
    auto& sys    = ctx.system();
    auto& staged = ctx.setup.staged;

    ImGui::TextDisabled( "Fixed for the whole run: every matrix is allocated against these and\n"
                         "every kernel is code-generated with them baked in." );

    stagedInt2Row( "Grid size", "--N", "Nx Ny, e.g. 400 400.", staged, /*omit_if_zero=*/false );
    stagedReal2Row( "System size", "--L", "L_x L_y in micrometres, e.g. 40 40.", staged );
    stagedCombo2Row( "Boundary", "--boundary", "x and y: zero or periodic.", staged );

    if ( ghostButton( "Re-seed from current configuration##setup_reseed" ) )
        ctx.setup.seedFrom( sys );
    attachTooltip( "Discard the staged edits and read these fields back from the loaded configuration." );
    };

    auto body_device = [&]() {
    auto& sys = ctx.system();

    {
        registryStringCombo( "Precision", ctx, "--precision",
                             { "fp16", "fp32", "fp64" }, { "fp16", "fp32", "fp64" },
                             std::string( DSL::precisionCeilingName( sys.precision ) ) );
    }
    {
        std::vector<std::string> values, labels;
        for ( const auto& b : BackendRegistry::all() ) {
            values.push_back( b.name );
            labels.push_back( std::string( b.name ) + " (" + BackendRegistry::precisionString( b ) + ")" );
        }
        registryStringCombo( "Backend", ctx, "--backend", values, labels, sys.backend );
    }
    {
        // The SELECTED backend's devices, not CUDA's: under --backend vulkan
        // this is what the Vulkan loader sees, which may be a different set in a
        // different order.
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--gpu" );
        const int                  n = Compute::Device::count( sys.backend );
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( "Device" );
        ImGui::SameLine( 150.f );
        ImGui::SetNextItemWidth( -1.f );
        if ( n <= 0 ) {
            ImGui::TextColored( Theme::warning(), "No %s devices visible", sys.backend.c_str() );
        } else if ( d ) {
            std::vector<std::string> labels;
            for ( int i = 0; i < n; ++i )
                labels.push_back( std::to_string( i ) + " - " + Compute::Device::info( sys.backend, i ).name );
            std::vector<const char*> items;
            for ( auto& s : labels ) items.push_back( s.c_str() );

            int sel = ( sys.cuda_device >= 0 && sys.cuda_device < n ) ? sys.cuda_device : 0;
            if ( ImGui::Combo( "##setup_gpu", &sel, items.data(), (int)items.size() ) )
                if ( sel != sys.cuda_device ) setInSetup( sys, *d, ParamValue{ sel } );
            if ( sel >= 0 && sel < n && ImGui::IsItemHovered() )
                ImGui::SetTooltip( "%s", Compute::Device::info( sys.backend, sel ).description.c_str() );
        }
    }
    {
        // What EVERY compiled backend sees, not just the selected one — the
        // same report the CLI prints at startup (printBackendDevices), so a
        // Vulkan-only build shows its Vulkan devices here instead of leaving
        // the impression that no device exists. Software drivers (llvmpipe
        // and friends) are enumerated too and ranked lowest by the backends.
        ImGui::SeparatorText( "Devices per backend" );
        for ( const auto& b : BackendRegistry::all() ) {
            const int  n_dev = Compute::Device::count( b.name );
            const int  sel   = Compute::Device::selected( b.name, sys.cuda_device );
            if ( n_dev <= 0 ) {
                ImGui::TextDisabled( "%s: no devices visible", b.display_name );
                continue;
            }
            ImGui::TextUnformatted( b.display_name );
            ImGui::SameLine();
            ImGui::TextDisabled( "%d device(s)", n_dev );
            ImGui::Indent();
            for ( int i = 0; i < n_dev; ++i ) {
                const auto info = Compute::Device::info( b.name, i );
                ImGui::BulletText( "%s%s", info.name.c_str(), ( i == sel ) ? "  [selected]" : "" );
                if ( ImGui::IsItemHovered() )
                    ImGui::SetTooltip( "%s", info.description.c_str() );
            }
            ImGui::Unindent();
        }
    }
    };

    auto body_solver = [&]() { stagedSolverSection( ctx ); };

    auto body_launch = [&]() {
    auto& sys = ctx.system();

    (void)labeledSwitch( "Start paused", ctx.setup.start_paused, "##setup_startpaused" );
    attachTooltip( "Create the solver and stop before the first step, so pumps, envelopes and\n"
                   "views can be set up against a real grid before time advances." );

    // With a staged import the launch config is built on the imported project's
    // base (CLI>project precedence), not the boot system; otherwise it is the
    // live configuration. Either way the staged structural edits are merged in.
    const std::string runstring =
        ctx.setup.import_staged ? composeLaunchRunstringFromBase( ctx.setup.import_runstring, ctx.setup.staged )
                                : composeLaunchRunstring( sys, ctx.setup.staged );

    if ( ghostButton( "Validate", ImVec2( 110.f, 0.f ) ) ) {
        // Host-side only, and it constructs nothing that survives: the candidate
        // SystemParameters prepareLaunch() builds is destroyed when `check` goes
        // out of scope. No device is touched.
        LaunchCandidate check = prepareLaunch( runstring );
        setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
    }
    attachTooltip( "Parse and range-check this configuration without starting anything." );

    ImGui::SameLine();
    if ( accentButton( "Launch", ImVec2( 110.f, 0.f ) ) ) {
        // Deferred on purpose: honouring it here would replace the session — and
        // therefore the SystemParameters this very render call is reading — from
        // inside the frame that is drawing it. GuiApp consumes it at the same
        // boundary it consumes pending_stop.
        ctx.pending_launch = runstring;
        have_report_       = false;
    }
    attachTooltip( "Validate, build a fresh session from this runstring and start it." );

    if ( have_report_ ) {
        ImGui::Separator();
        if ( report_ok_ && report_errors_.empty() )
            ImGui::TextColored( Theme::success(), "Configuration is valid." );
        for ( const auto& e : report_errors_ )
            ImGui::TextWrapped( "%s", ( "[error] " + e ).c_str() );
        for ( const auto& w : report_warnings_ )
            ImGui::TextWrapped( "%s", ( "[note] " + w ).c_str() );
    }

    ImGui::SeparatorText( "Runstring for this launch" );
    ImGui::TextDisabled( "%s", "Full configuration; edit physics and output in the Parameters window." );
    if ( runstring != runstring_cache_ ) {
        runstring_cache_ = runstring;
        runstring_buf_.assign( runstring_cache_.begin(), runstring_cache_.end() );
        runstring_buf_.push_back( '\0' );
    }
    if ( ghostButton( "Copy to Clipboard##setup_copy" ) )
        ImGui::SetClipboardText( runstring_cache_.c_str() );
    ImGui::SameLine();
    if ( ghostButton( "Save as Config...##setup_save" ) )
        ctx.windows.projects.openSaveConfig( runstring_cache_ );

    const float avail_y = ImGui::GetContentRegionAvail().y;
    ImGui::InputTextMultiline( "##setup_runstring", runstring_buf_.data(), runstring_buf_.size(),
                               ImVec2( -1.f, avail_y > 80.f ? avail_y : 80.f ),
                               ImGuiInputTextFlags_ReadOnly );
    };

    // --- inline sections: each group renders in place, in original order -----
    ImGui::SeparatorText( "System" );
    body_system();

    ImGui::SeparatorText( "Workspace" );
    body_workspace();

    ImGui::SeparatorText( "Grid & allocation" );
    body_grid();

    ImGui::SeparatorText( "Device & codegen" );
    body_device();

    ImGui::SeparatorText( "Solver & launch shape" );
    body_solver();

    ImGui::SeparatorText( "Launch" );
    body_launch();
}

namespace {
void setPathBuf( char* buf, std::size_t cap, const std::string& s ) {
    std::strncpy( buf, s.c_str(), cap - 1 );
    buf[cap - 1] = '\0';
}
std::string gridLabel( const PhoenixManifest& m ) {
    if ( m.N.size() < 2 ) return "";
    return std::to_string( m.N[0] ) + "\u00d7" + std::to_string( m.N[1] );
}
} // namespace

void SetupWindow::renderProjectTab( GuiContext& ctx ) {
    // --- group bodies (moved verbatim from the former section renderers) ------
    auto body_import = [&]() {
    // A staged import: show what will change, let the user Launch (or edit).
    if ( ctx.setup.import_staged ) {
        ImGui::TextColored( Theme::success(), "Import staged: %s",
                            ctx.setup.import_directive.file.c_str() );
        ImGui::TextDisabled( "The project config is the base; it is overlaid by these CLI arguments and your "
                             "edits. Edits to the grid rescale the restored matrices on Launch." );
        if ( !ctx.setup.import_diff.empty() ) {
            ImGui::SeparatorText( "What changed" );
            for ( const auto& l : ctx.setup.import_diff )
                ImGui::BulletText( "%s", l.c_str() );
        }
        if ( ghostButton( "Clear import##setup_clearimport" ) ) {
            // Clear only the staged import; keep the export-at-end and start-paused
            // settings.
            ctx.setup.import_staged       = false;
            ctx.setup.imported            = PhoenixLoadData{};
            ctx.setup.import_directive    = ProjectDirective{};
            ctx.setup.import_runstring.clear();
            ctx.setup.import_diff.clear();
            ctx.setup.import_log.clear();
            import_manifest_loaded_ = false;
            last_import_loaded_.clear();
            import_path_[0] = '\0';
        }
        return;
    }

    ImGui::InputText( "File##setup_import_path", import_path_, sizeof( import_path_ ) );
    ImGui::SameLine();
    if ( ghostButton( "Browse...##setup_import_browse" ) ) {
        const std::string p = pickProjectOpenPath( ctx.system().filehandler.workspacePath );
        if ( !p.empty() ) setPathBuf( import_path_, sizeof( import_path_ ), p );
    }
    readImportManifestIfChanged();

    if ( import_manifest_loaded_ ) {
        const auto& m = import_manifest_;
        ImGui::TextWrapped( "Profile: %s   |   Grid: %s   |   Precision: %s   |   Iterator: %s",
                            m.profile.c_str(), gridLabel( m ).c_str(), m.precision.c_str(),
                            m.iterator.c_str() );
        if ( !m.backend.empty() )
            ImGui::TextWrapped( "Backend: %s   |   Device: %s", m.backend.c_str(), m.device.c_str() );

        ImGui::SeparatorText( "Restore" );
        {
            ScopedDisabled lock( import_mode_ != 0 );
            if ( !m.matrices.empty() )
                (void)labeledSwitch( "Matrices (wavefunction / reservoir)", import_restore_matrices_,
                                     "##import_matrices" );
            if ( m.profile != "config-only" )
                (void)labeledSwitch( "Live state (time, iteration, dt, RNG)", import_restore_state_,
                                     "##import_state" );
        }
        if ( m.has_layout )
            (void)labeledSwitch( "Window layout", import_restore_layout_, "##import_layout" );
        if ( m.has_timeline )
            (void)labeledSwitch( "Change timeline", import_restore_timeline_, "##import_timeline" );
        if ( !m.snapshots.empty() )
            (void)labeledSwitch( "Snapshots", import_restore_snapshots_, "##import_snapshots" );

        ImGui::SeparatorText( "Mode" );
        const SegmentItem mode_items[] = { { "Resume (continue from saved state)", Theme::accent() },
                                           { "Replay from t=0", Theme::accent() } };
        (void)segmentedSingle( "##import_mode", mode_items, 2, import_mode_ );
        if ( import_mode_ != 0 ) {
            import_restore_matrices_ = false;
            import_restore_state_    = false;
        }
    } else if ( import_path_[0] ) {
        ImGui::TextColored( Theme::danger(), "%s",
                            "Pick a valid .phoenix project to review it." );
    }

    ImGui::Separator();
    {
        ScopedDisabled lock( !import_manifest_loaded_ );
        if ( ghostButton( "Import (stage)##setup_import_stage", ImVec2( 150.f, 0.f ) ) )
            raiseImport( ctx, /*run_now=*/false );
        ImGui::SameLine();
        if ( accentButton( "Import & run now##setup_import_run", ImVec2( 150.f, 0.f ) ) )
            raiseImport( ctx, /*run_now=*/true );
    }
    attachTooltip( "Import stages the project into this configuration (review the diff).\n"
                   "Import & run now also launches it — paused after the restored state." );
    };

    auto body_export = [&]() {
    auto& setup = ctx.setup;
    (void)labeledSwitch( "Export .phoenix project at end", setup.export_project, "##setup_export_project" );
    ImGui::TextDisabled( "Additive: the run still writes its workspace folder; this also writes a project." );

    {
        ScopedDisabled lock( !setup.export_project );
        if ( !export_synced_ ) {
            setPathBuf( export_buf_, sizeof( export_buf_ ), setup.export_path );
            export_synced_ = true;
        }
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::InputText( "##setup_export_path", export_buf_, sizeof( export_buf_ ) ) )
            setup.export_path = export_buf_;
    }
    attachTooltip( "Empty = <--path>/<name>.phoenix" );
    };

    // --- inline sections: import review then the additive export-at-end ------
    ImGui::SeparatorText( "Import project" );
    body_import();

    ImGui::SeparatorText( "Export at end" );
    body_export();
}

void SetupWindow::raiseImport( GuiContext& ctx, bool run_now ) {
    if ( import_path_[0] == '\0' ) return;
    ProjectDirective d;
    d.verb    = ProjectDirective::Verb::Import;
    d.file    = import_path_;
    d.replay  = import_mode_ != 0;
    ctx.pending_setup_import = SetupImportRequest{ d, run_now,
                                                   import_restore_matrices_, import_restore_state_,
                                                   import_restore_layout_, import_restore_snapshots_,
                                                   import_restore_timeline_ };
    have_report_ = false;
}

void SetupWindow::readImportManifestIfChanged() {
    if ( std::string( import_path_ ) == last_import_loaded_ ) return;
    last_import_loaded_        = import_path_;
    import_manifest_loaded_    = false;
    if ( import_path_[0] == '\0' ) return;

    std::string err;
    if ( !PhoenixProject::readManifest( import_path_, import_manifest_, err ) ) {
        import_manifest_loaded_ = false;
        return;
    }
    import_manifest_loaded_    = true;
    import_mode_               = 0;
    import_restore_matrices_   = !import_manifest_.matrices.empty();
    import_restore_state_      = import_manifest_.profile != "config-only";
    import_restore_layout_     = import_manifest_.has_layout;
    import_restore_timeline_   = import_manifest_.has_timeline;
    import_restore_snapshots_  = !import_manifest_.snapshots.empty();
}


} // namespace PHOENIX::Gui

#endif // SFML_RENDER
