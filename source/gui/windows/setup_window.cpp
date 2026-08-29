#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"

#include <cstdio>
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
#include "system/system_parameters.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/window_frame.hpp"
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

// One staged structural text field. Returns true when the text changed.
bool stagedTextRow( const char* label, const char* key, const char* hint,
                    std::map<std::string, std::string>& staged ) {
    std::string& value = staged[key];
    char         buf[256];
    std::strncpy( buf, value.c_str(), sizeof( buf ) - 1 );
    buf[sizeof( buf ) - 1] = '\0';

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##setup_" ) + key;
    const bool changed = ImGui::InputText( id.c_str(), buf, sizeof( buf ) );
    if ( changed ) value = buf;
    if ( hint ) attachTooltip( "%s", hint );
    return changed;
}

// Split a staged "a b" value into its two halves (empty -> both empty).
void splitPair( const std::string& v, std::string& a, std::string& b ) {
    std::istringstream iss( v );
    iss >> a >> b;
}

// Two integer inputs backing one two-value staged flag (--N, --subgrids).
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
    ImGui::SetNextItemWidth( 100.f );
    const std::string id_a = std::string( "##setup_" ) + key + "_a";
    const std::string id_b = std::string( "##setup_" ) + key + "_b";
    bool changed = false;
    if ( ImGui::Combo( id_a.c_str(), &a, kNames, 2 ) ) changed = true;
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 100.f );
    if ( ImGui::Combo( id_b.c_str(), &b, kNames, 2 ) ) changed = true;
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
    if ( ImGui::Checkbox( id.c_str(), &on ) )
        value = on ? "true" : "false";
    if ( hint ) attachTooltip( "%s", hint );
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
    // New id — the only one this stage adds. Never renamed afterwards: users'
    // imgui.ini dock layouts will reference it from now on.
    beginWindow( ctx, "Setup##setup", nullptr );

    auto& sys = ctx.system();
    ctx.setup.ensureSeeded( sys );

    // A finished run's results are still on screen (frozen panels, plots,
    // tracked series). Say so, because the Setup window reappearing otherwise
    // reads like the run was discarded.
    if ( ctx.session && ctx.session->state() == SimulationSession::State::Finished ) {
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 0.55f, 0.80f, 0.60f, 1.f ) );
        ImGui::TextWrapped( "The previous run finished. Its panels, plots and tracked series are kept as "
                            "results; launching again replaces them." );
        ImGui::PopStyleColor();
        ImGui::Separator();
    }

    renderWorkspaceSection( ctx );
    renderStructuralSection( ctx );
    renderLaunchSection( ctx );

    endWindow();
}

void SetupWindow::renderWorkspaceSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    ImGui::SeparatorText( "Workspace" );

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
    if ( ImGui::Button( "Browse...##setup_ws", ImVec2( 100.f, 0.f ) ) ) {
        const std::string picked = pickDirectoryPath( sys.filehandler.workspacePath );
        if ( !picked.empty() ) {
            std::strncpy( workspace_buf_, picked.c_str(), sizeof( workspace_buf_ ) - 1 );
            workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
            commit();
        }
    }

    ImGui::TextDisabled( "Run output: %srun_NNN/", sys.filehandler.workspacePath.c_str() );
}

void SetupWindow::renderStructuralSection( GuiContext& ctx ) {
    auto& sys    = ctx.system();
    auto& staged = ctx.setup.staged;

    ImGui::SeparatorText( "Grid and allocation" );
    ImGui::TextDisabled( "Fixed for the whole run: every matrix is allocated against these and\n"
                         "every kernel is code-generated with them baked in." );

    stagedInt2Row( "Grid size", "--N", "Nx Ny, e.g. 400 400.", staged, /*omit_if_zero=*/false );
    stagedReal2Row( "System size", "--L", "L_x L_y in micrometres, e.g. 40 40.", staged );
    stagedInt2Row( "Subgrids", "--subgrids",
                   "Columns Rows. Must divide the grid. Leave both 0 to let PHOENIX choose.", staged, /*omit_if_zero=*/true );
    stagedCombo2Row( "Boundary", "--boundary", "x and y: zero or periodic.", staged );
    stagedFlagRow( "TE/TM splitting", "-tetm", "Twin mode: splits the wavefunction and activates g_pm / delta_LT.", staged );
    stagedFlagRow( "Dense allocation", "-dense",
                   "Allocate every matrix (reservoir, pump, pulse, potential, FFT) even when no "
                   "corresponding envelope was given, so those features can be switched on later "
                   "from the GUI without restarting. Costs memory.",
                   staged );

    if ( ImGui::SmallButton( "Re-seed from current configuration##setup_reseed" ) )
        ctx.setup.seedFrom( sys );
    attachTooltip( "Discard the staged edits and read these fields back from the loaded configuration." );

    ImGui::SeparatorText( "Device and codegen" );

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
            ImGui::TextColored( ImVec4( 0.95f, 0.60f, 0.20f, 1.f ), "No %s devices visible", sys.backend.c_str() );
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
    {
        std::vector<std::string> keys;
        for ( const auto& entry : SolverFactory::available_solvers() ) keys.push_back( entry.first );
        registryStringCombo( "Iterator", ctx, "--iterator", keys, keys, sys.iterator );
    }
}

void SetupWindow::renderLaunchSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    ImGui::SeparatorText( "Launch" );

    ImGui::Checkbox( "Start paused", &ctx.setup.start_paused );
    attachTooltip( "Create the solver and stop before the first step, so pumps, envelopes and\n"
                   "views can be set up against a real grid before time advances." );

    const std::string runstring = composeLaunchRunstring( sys, ctx.setup.staged );

    if ( ImGui::Button( "Validate", ImVec2( 110.f, 0.f ) ) ) {
        // Host-side only, and it constructs nothing that survives: the candidate
        // SystemParameters prepareLaunch() builds is destroyed when `check` goes
        // out of scope. No device is touched.
        LaunchCandidate check = prepareLaunch( runstring );
        setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
    }
    attachTooltip( "Parse and range-check this configuration without starting anything." );

    ImGui::SameLine();
    if ( ImGui::Button( "Launch", ImVec2( 110.f, 0.f ) ) ) {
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
            ImGui::TextColored( ImVec4( 0.55f, 0.80f, 0.60f, 1.f ), "Configuration is valid." );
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
    if ( ImGui::SmallButton( "Copy to Clipboard##setup_copy" ) )
        ImGui::SetClipboardText( runstring_cache_.c_str() );
    ImGui::SameLine();
    if ( ImGui::SmallButton( "Save as Config...##setup_save" ) )
        ctx.windows.config.openSaveDialog( runstring_cache_ );

    const float avail_y = ImGui::GetContentRegionAvail().y;
    ImGui::InputTextMultiline( "##setup_runstring", runstring_buf_.data(), runstring_buf_.size(),
                               ImVec2( -1.f, avail_y > 80.f ? avail_y : 80.f ),
                               ImGuiInputTextFlags_ReadOnly );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
