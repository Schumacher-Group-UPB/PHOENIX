/**
 * @file setup_configure_sections.cpp
 * @brief Setup window Configure tab sections: system picker, workspace, grid, device and launch.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "imgui.h"
#include "imspinner.h"

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "session/simulation_session.hpp"
#include "system/definition/system_catalog.hpp"
#include "system/system_parameters.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Gui::setup_form;

namespace {

/**
 * @brief Writes a registry parameter in Setup edit context.
 * No solver exists yet, so there is nothing to pause and nothing to mark dirty:
 * the value is simply what the next launch is built from.
 * @param[in,out] sys [SystemParameters&] Parameter set the next launch is built from.
 * @param[in] d [const ParameterDescriptor&] Descriptor whose setter is invoked, when it has one.
 * @param[in] v [const ParamValue&] Value to write.
 */
void setInSetup( SystemParameters& sys, const ParameterDescriptor& d, const ParamValue& v ) {
    if ( d.set ) d.set( sys, v );
}

/**
 * @brief Splits a staged "a b" value into its two halves.
 * @param[in] v [const std::string&] Staged value holding two whitespace-separated tokens.
 * @param[in,out] a [std::string&] Receives the first token, empty when absent.
 * @param[in,out] b [std::string&] Receives the second token, empty when absent.
 */
void splitPair( const std::string& v, std::string& a, std::string& b ) {
    std::istringstream iss( v );
    iss >> a >> b;
}

/**
 * @brief Draws two integer inputs backing one two-value staged flag.
 * @param[in] label [const char*] Row label.
 * @param[in] unit [const char*] Appended to the label when non-empty.
 * @param[in] key [const char*] Staged flag name, also the ImGui id suffix.
 * @param[in] hint [const char*] Tooltip text, or null for none.
 * @param[in,out] staged [std::map<std::string, std::string>&] Staged flag values; the entry for @p key is edited.
 * @param[in,out] link [bool&] When true, editing one axis mirrors the value onto the other.
 * @param[in] omit_if_zero [bool] Emits an empty staged value for a 0 0 pair instead of "0 0".
 * @return [bool] true when either input changed.
 */
bool stagedInt2Row( const char* label, const char* unit, const char* key, const char* hint,
                    std::map<std::string, std::string>& staged, bool& link,
                    bool omit_if_zero ) {
    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    int a = 0, b = 0;
    try { a = std::stoi( a_s ); } catch ( ... ) {}
    try { b = std::stoi( b_s ); } catch ( ... ) {}

    ImGui::AlignTextToFramePadding();
    if ( unit && unit[0] ) ImGui::Text( "%s (%s)", label, unit );
    else                   ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );

    const std::string base = std::string( "##setup_" ) + key;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "X" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 90.f );
    const bool a_changed = dragOrEditInt( ( base + "_x" ).c_str(), &a, 1.f, 1, 1000000 );

    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Y" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 90.f );
    const bool b_changed = dragOrEditInt( ( base + "_y" ).c_str(), &b, 1.f, 1, 1000000 );
    if ( hint ) attachTooltip( "%s", hint );

    bool changed = a_changed || b_changed;
    if ( a_changed || b_changed ) {
        if ( link && a_changed && !b_changed )      b = a;
        else if ( link && b_changed && !a_changed ) a = b;
        if ( omit_if_zero && a == 0 && b == 0 )
            value.clear();
        else
            value = std::to_string( a ) + " " + std::to_string( b );
    }

    ImGui::SameLine();
    if ( toggleChip( ( std::string( ICON_LINK ) + base + "_link" ).c_str(), link,
                     Theme::accent() ) ) {}
    attachTooltip( "Link X and Y: editing one mirrors the other." );
    return changed;
}

/**
 * @brief Two combos backing one two-value staged flag (--boundary).
 * The per-option tooltip is set on each segment rather than on the row: a single
 * row hint would only ever show for the last-drawn segment.
 * @param[in] label [const char*] Row label.
 * @param[in] key [const char*] Staged flag name, also the ImGui id suffix.
 * @param[in] hint [const char*] Unused; the tooltip is fixed.
 * @param[in,out] staged [std::map<std::string, std::string>&] Staged flag values; the entry for @p key is edited.
 * @return [bool] true when either axis changed.
 */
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
    (void)hint;
    const SegmentItem items[] = { { "zero", Theme::accent(), "Zero (fixed) boundary on this axis." },
                                  { "periodic", Theme::accent(), "Periodic boundary: opposite edges wrap." } };
    bool changed = false;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "X" );
    ImGui::SameLine();
    if ( segmentedSingle( id_a.c_str(), items, 2, a ) ) changed = true;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Y" );
    ImGui::SameLine();
    if ( segmentedSingle( id_b.c_str(), items, 2, b ) ) changed = true;
    if ( changed )
        value = std::string( kNames[a] ) + " " + std::string( kNames[b] );
    attachTooltip( "zero = reflecting wall, periodic = wrap. `absorber <coefficient>` is a CLI/parameter-file option; "
                   "editing these two toggles rewrites the condition as zero/periodic." );
    return changed;
}

}

void SetupWindow::renderSystemSection( GuiContext& ctx ) {
    System::SystemCatalog& cat    = ctx.catalog;
    const std::string      active = ctx.system().system_name;

    formLabel( "System" );

    constexpr float kCardW = 230.f;
    const float  spacing   = ImGui::GetStyle().ItemSpacing.x;
    const float  start_x   = ImGui::GetCursorPosX();
    const float  right_lim = start_x + ImGui::GetContentRegionAvail().x;
    const ImVec2 wp        = ImGui::GetWindowPos();
    float        right_edge = start_x;
    bool         first      = true;

    const auto& entries = cat.entries();
    for ( std::size_t ei = 0; ei < entries.size(); ++ei ) {
        const auto& e = entries[ei];
        if ( !first && right_edge + spacing + kCardW <= right_lim ) ImGui::SameLine();

        const bool is_active   = ( e.selection == active );
        const bool is_selected = ( e.selection == ctx.setup.selected_system ) && !is_active;
        const std::string title = e.label + ( e.builtin ? "" : " *" );
        const std::string id    = title + "##setup_sys_" + std::to_string( ei );
        const std::string tip   = ( e.builtin ? std::string( "Built-in system" ) : ( "Loaded file: " + e.path ) ) +
                                  "\nClick to select for the next launch.";
        if ( selectCard( id.c_str(), e.description.c_str(), is_selected, is_active, Theme::accent(),
                         tip.c_str(), kCardW ) ) {
            ctx.setup.selected_system = is_active ? active : e.selection;
            ctx.setup.system_error.clear();
        }
        const ImVec2 mx = ImGui::GetItemRectMax();
        right_edge      = mx.x - wp.x;
        first           = false;
    }

    {
        const float bw = ImGui::CalcTextSize( "Load file..." ).x + 2.f * ImGui::GetStyle().FramePadding.x;
        if ( !first && right_edge + spacing + bw <= right_lim ) ImGui::SameLine();
        if ( ghostButton( "Load file...##setup_system_load" ) ) {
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
    }
    attachTooltip( "Load a .system file and add it to the list." );

    const std::string staged     = ctx.setup.selected_system;
    const int         staged_idx = cat.indexOf( staged );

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

    if ( staged_idx >= 0 && !staged.empty() && staged != active )
        ImGui::TextDisabled( "Selected: %s - press Launch to switch.", staged.c_str() );
    else
        ImGui::TextDisabled( "Active system: %s", active.c_str() );
}

void SetupWindow::renderWorkspaceSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    if ( !workspace_synced_ ) {
        std::strncpy( workspace_buf_, sys.filehandler.workspacePath.c_str(), sizeof( workspace_buf_ ) - 1 );
        workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
        workspace_synced_                            = true;
    }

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
}

void SetupWindow::renderGridSection( GuiContext& ctx ) {
    auto& sys    = ctx.system();
    auto& staged = ctx.setup.staged;

    const float content_right = formLeft() + ImGui::GetContentRegionAvail().x;

    stagedInt2Row( "Grid size", nullptr, "--N", "Grid points Nx Ny, e.g. 400 400.", staged,
                   grid_link_, false );
    stagedInt2Row( "System size", "\xC2\xB5m", "--L", "Physical size Lx Ly in micrometres, e.g. 40 40.",
                   staged, system_link_, false );
    stagedCombo2Row( "Boundary", "--boundary", "x and y: zero or periodic.", staged );

    const float bw = ImGui::CalcTextSize( ICON_ROTATE_LEFT ).x + 2.f * ImGui::GetStyle().FramePadding.x;
    ImGui::SameLine();
    ImGui::SetCursorPosX( std::max( content_right - bw, ImGui::GetCursorPosX() ) );
    if ( ghostButton( ICON_ROTATE_LEFT "##setup_reseed" ) )
        ctx.setup.seedFrom( sys );
    attachTooltip( "Reset: discard the staged edits and read these fields back from the loaded configuration." );
}

void SetupWindow::renderDeviceSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--precision" );
        static const char* kPrec[]    = { "fp16", "fp32", "fp64" };
        const char*        ptip       = ( d && d->tooltip ) ? d->tooltip : nullptr;
        const SegmentItem  items[]    = { { kPrec[0], Theme::accent(), ptip },
                                          { kPrec[1], Theme::accent(), ptip },
                                          { kPrec[2], Theme::accent(), ptip } };
        const std::string  cur        = DSL::precisionCeilingName( sys.precision );
        int                sel        = 1;
        for ( int i = 0; i < 3; ++i )
            if ( cur == kPrec[i] ) { sel = i; break; }

        formLabel( "Precision" );
        if ( segmentedSingle( "##setup_precision", items, 3, sel ) && d )
            setInSetup( sys, *d, ParamValue{ std::string( kPrec[sel] ) } );
        formRowEnd();
    }

    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--backend" );

        formLabel( "Backend" );
        constexpr float kCardW = 175.f;
        const float  spacing    = ImGui::GetStyle().ItemSpacing.x;
        const float  start_x    = ImGui::GetCursorPosX();
        const float  right_lim  = start_x + ImGui::GetContentRegionAvail().x;
        const ImVec2 wp         = ImGui::GetWindowPos();
        float        right_edge = start_x;
        bool         first      = true;
        for ( const auto& b : BackendRegistry::all() ) {
            const std::string name( b.name );
            ImVec4            color = Theme::accent();
            if ( name == "cuda" )        color = Theme::success();
            else if ( name == "vulkan" ) color = Theme::danger();

            std::string subtitle;
            if ( Compute::Device::count( name ) <= 0 ) {
                subtitle = "no device";
            } else {
                const auto info = Compute::Device::info( name, 0 );
                for ( const auto& dd : info.details )
                    if ( dd.first == "Driver Version" ) { subtitle = "Driver " + dd.second; break; }
                if ( subtitle.empty() ) subtitle = BackendRegistry::precisionString( b );
            }

            if ( !first && right_edge + spacing + kCardW <= right_lim ) ImGui::SameLine();

            const bool sel = ( sys.backend == name );
            if ( selectCard( ( name + "##setup_backend_" + name ).c_str(), subtitle.c_str(), sel, sel,
                             color, BackendRegistry::precisionString( b ).c_str(), kCardW ) ) {
                if ( d && !sel ) setInSetup( sys, *d, ParamValue{ name } );
            }
            const ImVec2 mx = ImGui::GetItemRectMax();
            right_edge      = mx.x - wp.x;
            first           = false;
        }
    }

    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--gpu" );
        const int                  n = Compute::Device::count( sys.backend );
        formLabel( "Device" );
        if ( n <= 0 ) {
            ImGui::TextColored( Theme::warning(), "No %s devices visible", sys.backend.c_str() );
        } else if ( d ) {
            std::vector<std::string> labels;
            std::vector<std::string> descs;
            std::vector<SegmentItem> items;
            labels.reserve( (std::size_t)n );
            descs.reserve( (std::size_t)n );
            items.reserve( (std::size_t)n );
            for ( int i = 0; i < n; ++i ) {
                const auto info = Compute::Device::info( sys.backend, i );
                labels.push_back( std::to_string( i ) + " - " + info.name );
                descs.push_back( info.description.empty() ? info.name : info.description );
                items.push_back( SegmentItem{ labels.back().c_str(), Theme::accent(),
                                              descs.back().c_str() } );
            }
            int sel = ( sys.cuda_device >= 0 && sys.cuda_device < n ) ? sys.cuda_device : 0;
            if ( segmentedSingle( "##setup_gpu", items.data(), n, sel ) && sel != sys.cuda_device )
                setInSetup( sys, *d, ParamValue{ sel } );
            formRowEnd();
        }
    }
}

void SetupWindow::renderLaunchSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    (void)labeledSwitch( "Start paused", ctx.setup.start_paused, "##setup_startpaused" );
    attachTooltip( "Create the solver and stop before the first step, so pumps, envelopes and\n"
                   "views can be set up against a real grid before time advances." );

    const bool switch_system = !ctx.setup.import_staged && !ctx.setup.selected_system.empty()
                               && ctx.setup.selected_system != sys.system_name;
    const std::string runstring =
        ctx.setup.import_staged ? composeLaunchRunstringFromBase( ctx.setup.import_runstring, ctx.setup.staged )
        : switch_system ? composeSystemSwitchRunstring( sys, ctx.setup.selected_system, ctx.setup.staged )
                        : composeLaunchRunstring( sys, ctx.setup.staged );

    const auto syncRunstring = [&]( const std::string& text ) {
        const std::size_t cap = std::max<std::size_t>( text.size() + 2048, 8192 );
        runstring_buf_.assign( cap, '\0' );
        std::copy( text.begin(), text.end(), runstring_buf_.begin() );
    };
    if ( runstring != runstring_cache_ ) {
        runstring_cache_ = runstring;
        if ( !runstring_dirty_ ) syncRunstring( runstring_cache_ );
    }
    const std::string effective =
        runstring_buf_.empty() ? runstring_cache_ : std::string( runstring_buf_.data() );

    if ( ghostButton( "Validate", ImVec2( 110.f, 0.f ) ) ) {
        LaunchCandidate check = prepareLaunch( effective );
        setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
    }
    attachTooltip( "Parse and range-check this configuration without starting anything." );

    ImGui::SameLine();
    {
        ScopedDisabled lock( ctx.launch_busy );
        if ( accentButton( ctx.launch_busy ? "Launching..." : "Launch", ImVec2( 110.f, 0.f ) ) ) {
            ctx.pending_launch = effective;
            have_report_       = false;
        }
    }
    attachTooltip( "Validate, build a fresh session from this runstring and start it." );
    if ( ctx.launch_busy ) {
        ImGui::SameLine();
        ImGui::TextDisabled( "%s", ctx.launch_stage && *ctx.launch_stage ? ctx.launch_stage
                                                                        : "Preparing run..." );
        ImGui::SameLine();
        const ImColor spin_col( Theme::accent() );
        ImSpinner::SpinnerDots( "##launch_spin", &launch_spinner_, 4.f, 2.f, spin_col, 1.6f, 8 );
    }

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
    if ( runstring_dirty_ )
        ImGui::TextColored( Theme::warning(), "Edited: this exact text is what Launch will run." );
    else
        ImGui::TextDisabled( "Full configuration; edit it below, or use the Parameters window." );

    if ( ghostButton( "Copy to Clipboard##setup_copy" ) )
        ImGui::SetClipboardText( effective.c_str() );
    ImGui::SameLine();
    if ( ghostButton( "Save as Config...##setup_save" ) )
        ctx.windows.projects.openSaveConfig( effective );
    ImGui::SameLine();
    if ( ghostButton( "Parameters##setup_params" ) )
        ctx.windows.parameters.open = true;
    attachTooltip( "Open the Parameters window to edit physics, time and output." );
    ImGui::SameLine();
    if ( ghostButton( ICON_ROTATE_LEFT "##setup_runstring_reset" ) ) {
        runstring_dirty_ = false;
        runstring_cache_ = runstring;
        syncRunstring( runstring );
    }
    attachTooltip( "Reset the runstring to the configuration above." );

    const float avail_y = ImGui::GetContentRegionAvail().y;
    if ( ImGui::InputTextMultiline( "##setup_runstring", runstring_buf_.data(), runstring_buf_.size(),
                                    ImVec2( -1.f, avail_y > 80.f ? avail_y : 80.f ) ) )
        runstring_dirty_ = true;
}

}

#endif
