/**
 * @file setup_configure_sections.cpp
 * @brief Setup window Configure tab sections: system picker, workspace, grid, device and launch.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <variant>
#include <vector>
#include "imgui.h"
#include "imspinner.h"

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "session/simulation_session.hpp"
#include "system/boundary.hpp"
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
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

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
 * @brief Draws two numeric inputs backing one two-value staged flag.
 * Label, unit and tooltip come from the flag's registry descriptor.
 * @param[in] key [const char*] CLI key of the staged flag, also the ImGui id suffix.
 * @param[in,out] staged [std::map<std::string, std::string>&] Staged flag values; the entry for @p key is edited.
 * @param[in,out] link [bool&] When true, editing one axis mirrors the value onto the other.
 * @param[in] integer [bool] True for whole-number fields; false keeps the full precision of a real value.
 * @return [bool] true when either input changed.
 */
bool stagedNum2Row( const char* key, std::map<std::string, std::string>& staged, bool& link, bool integer ) {
    const ParameterDescriptor* d = ParameterRegistry::findParameter( key );
    const char* label = ( d && d->display_name ) ? d->display_name : key;
    const char* unit  = d ? d->unit : nullptr;
    const char* hint  = d ? d->tooltip : nullptr;

    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    double a = std::strtod( a_s.c_str(), nullptr );
    double b = std::strtod( b_s.c_str(), nullptr );

    ImGui::AlignTextToFramePadding();
    if ( unit && unit[0] ) ImGui::Text( "%s (%s)", label, PHOENIX::Units::displayUnit( unit ).c_str() );
    else                   ImGui::TextUnformatted( label );
    ImGui::SameLine( formControlColumn() );

    const std::string base = std::string( "##setup_" ) + key;
    const auto        field = [&]( const char* axis, double& v ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( axis );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        const std::string id = base + ( axis[0] == 'X' ? "_x" : "_y" );
        if ( integer ) {
            int iv = (int)v;
            if ( !dragOrEditInt( id.c_str(), &iv, 1.f, 1, 1000000 ) ) return false;
            v = iv;
            return true;
        }
        return dragOrEditDouble( id.c_str(), &v, 0.1f, 1e-9, 1e9, "%.6g" );
    };

    const bool a_changed = field( "X", a );
    ImGui::SameLine();
    const bool b_changed = field( "Y", b );
    if ( hint ) attachTooltip( "%s", hint );

    const bool changed = a_changed || b_changed;
    if ( changed ) {
        if ( link && a_changed && !b_changed )      b = a;
        else if ( link && b_changed && !a_changed ) a = b;
        value = integer ? std::to_string( (long long)a ) + " " + std::to_string( (long long)b )
                        : formatRealShort( a ) + " " + formatRealShort( b );
    }

    ImGui::SameLine();
    if ( toggleChip( ( std::string( ICON_LINK ) + base + "_link" ).c_str(), link,
                     Theme::accent() ) ) {}
    attachTooltip( "Link X and Y: editing one mirrors the other." );
    return changed;
}

/**
 * @brief Draws one axis of `--boundary`: the condition kind and, where the kind has one, its value.
 * @param[in] axis [const char*] Axis name, "X" or "Y"; used in the label and the ImGui ids.
 * @param[in,out] spec [BoundarySpec&] Condition of the axis; edited in place.
 * @param[in] tooltip [const char*] Tooltip of the row, or null for none.
 * @return [bool] true when the kind or the value changed.
 */
bool boundaryAxisRow( const char* axis, BoundarySpec& spec, const char* tooltip ) {
    static const BoundaryKind kKinds[] = { BoundaryKind::Zero, BoundaryKind::Periodic, BoundaryKind::Absorber,
                                           BoundaryKind::Dirichlet, BoundaryKind::Neumann };
    const std::string label = std::string( "Boundary " ) + axis;
    const std::string id    = std::string( "##setup_boundary_" ) + axis;

    formLabel( label.c_str() );
    int cur = 0;
    for ( int i = 0; i < 5; ++i )
        if ( kKinds[i] == spec.kind ) cur = i;

    bool changed = false;
    ImGui::SetNextItemWidth( Layout::fieldMd() );
    if ( ImGui::BeginCombo( ( id + "_kind" ).c_str(), boundaryKindName( kKinds[cur] ) ) ) {
        for ( int i = 0; i < 5; ++i )
            if ( ImGui::Selectable( boundaryKindName( kKinds[i] ), i == cur ) && i != cur ) {
                spec.kind = kKinds[i];
                changed   = true;
            }
        ImGui::EndCombo();
    }
    if ( tooltip ) attachTooltip( "%s", tooltip );

    if ( spec.kind == BoundaryKind::Absorber ) {
        double c = (double)spec.absorber;
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        if ( dragOrEditDouble( ( id + "_c" ).c_str(), &c, 0.005f, 0.0, 1.0, "%.3f" ) ) {
            spec.absorber = (Type::real)c;
            changed       = true;
        }
        attachTooltip( "Absorber coefficient in [0, 1]: 0 is the zero wall, 1 a lossless mirror, about 0.25 absorbs most." );
    } else if ( spec.kind == BoundaryKind::Dirichlet || spec.kind == BoundaryKind::Neumann ) {
        double v = (double)spec.value;
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        if ( dragOrEditDouble( ( id + "_v" ).c_str(), &v, 0.01f, -1e9, 1e9, "%.4g" ) ) {
            spec.value = (Type::real)v;
            changed    = true;
        }
        attachTooltip( spec.kind == BoundaryKind::Dirichlet ? "Wall value held by every ghost cell."
                                                            : "Outward normal derivative; 0 is a zero-flux wall." );
    }
    return changed;
}

/**
 * @brief Draws the per-axis `--boundary` rows and writes the staged text back through the CLI serialiser.
 * @param[in,out] staged [std::map<std::string, std::string>&] Staged flag values; the `--boundary` entry is edited.
 * @return [bool] true when either axis changed.
 */
bool stagedBoundaryRows( std::map<std::string, std::string>& staged ) {
    static ClauseDraft draft;

    const ParameterDescriptor* d = ParameterRegistry::findParameter( "--boundary" );
    std::string&               value = staged["--boundary"];
    SystemParameters&          s = stagedClauseDraft( draft, "--boundary", value, &SystemParameters::parseBoundaryClause );

    bool changed = boundaryAxisRow( "X", s.p.boundary_x, d ? d->tooltip : nullptr );
    if ( boundaryAxisRow( "Y", s.p.boundary_y, d ? d->tooltip : nullptr ) ) changed = true;

    if ( changed ) {
        value = s.p.boundary_x == s.p.boundary_y
                    ? formatBoundarySpec( s.p.boundary_x )
                    : formatBoundarySpec( s.p.boundary_x ) + " " + formatBoundarySpec( s.p.boundary_y );
        draft.text = value;
    }
    return changed;
}

}

void SetupWindow::renderSystemSection( GuiContext& ctx ) {
    System::SystemCatalog& cat    = ctx.catalog;
    const std::string      active = ctx.system().system_name;

    int         columns = 1;
    const float card_w  = cardRowLayout( 230.f, columns );

    const auto& entries = cat.entries();
    for ( std::size_t ei = 0; ei < entries.size(); ++ei ) {
        const auto& e = entries[ei];
        if ( ei % (std::size_t)columns != 0 ) ImGui::SameLine();

        const bool is_active   = ( e.selection == active );
        const bool is_selected = ( e.selection == ctx.setup.selected_system ) && !is_active;
        const std::string title = e.label + ( e.builtin ? "" : " *" );
        const std::string id    = title + "##setup_sys_" + std::to_string( ei );
        const std::string tip   = ( e.builtin ? std::string( "Built-in system" ) : ( "Loaded file: " + e.path ) ) +
                                  "\nClick to select for the next launch.";
        if ( selectCard( id.c_str(), e.description.c_str(), is_selected, is_active, Theme::accent(),
                         tip.c_str(), card_w ) ) {
            ctx.setup.selected_system = is_active ? active : e.selection;
            ctx.setup.system_error.clear();
        }
    }

    {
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

    ImGui::Dummy( ImVec2( 0.f, ImGui::GetStyle().ItemSpacing.y ) );
    ImGui::TextDisabled( "Workspace folder" );
    ImGui::SetNextItemWidth( -Layout::fieldMd() );
    if ( ImGui::InputText( "##setup_workspace", workspace_buf_, sizeof( workspace_buf_ ),
                           ImGuiInputTextFlags_EnterReturnsTrue ) )
        commit();
    attachTooltip( "Everything this session writes lives under this folder (--path).\n"
                   "Each launch gets its own run_NNN/ subfolder; saved layouts and\n"
                   "configs stay at the workspace root." );

    ImGui::SameLine();
    if ( ghostButton( "Browse...##setup_ws", Layout::buttonMd() ) ) {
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

    stagedNum2Row( "--N", staged, grid_link_, true );
    stagedNum2Row( "--L", staged, system_link_, false );
    stagedBoundaryRows( staged );

    const float bw = ImGui::CalcTextSize( ICON_ROTATE_LEFT ).x + 2.f * ImGui::GetStyle().FramePadding.x;
    ImGui::SameLine();
    ImGui::SetCursorPosX( std::max( content_right - bw, ImGui::GetCursorPosX() ) );
    if ( ghostButton( ICON_ROTATE_LEFT "##setup_reseed" ) )
        ctx.setup.seedFrom( sys );
    attachTooltip( "Reset: discard the staged edits and read these fields back from the loaded configuration." );
}

void SetupWindow::renderTimeRows( GuiContext& ctx ) {
    struct TimeRow {
        const char* key;   ///< Registry key of the parameter.
        const char* label; ///< Row quantity name; the unit is appended.
        float       speed; ///< Drag speed of the field.
    };
    static const TimeRow kRows[] = { { "--tmax", "Duration", 1.f }, { "--tstep", "\xCE\x94t", 1e-3f } };

    auto& sys = ctx.system();
    for ( const TimeRow& row : kRows ) {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( row.key );
        if ( !d || !d->get || !d->set ) continue;
        double value = (double)std::get<Type::real>( d->get( sys ) );

        formLabel( axisLabel( row.label, Unit::Kind::Time ).c_str() );
        ImGui::SetNextItemWidth( Layout::fieldMd() );
        if ( dragOrEditDouble( ( std::string( "##setup_time_" ) + row.key ).c_str(), &value, row.speed, 1e-9, 1e9,
                               "%.6g" ) )
            setInSetup( sys, *d, ParamValue{ (Type::real)value } );
        if ( d->tooltip ) attachTooltip( "%s", d->tooltip );
        formRowEnd();
    }
}

void SetupWindow::renderDeviceSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--precision" );
        std::vector<std::string> precisions;
        if ( d && d->choices ) {
            std::istringstream names( d->choices );
            for ( std::string n; names >> n; ) precisions.push_back( n );
        }
        const char*              ptip = ( d && d->tooltip ) ? d->tooltip : nullptr;
        std::vector<SegmentItem> items;
        for ( const auto& n : precisions ) items.push_back( SegmentItem{ n.c_str(), Theme::accent(), ptip } );
        const std::string cur = DSL::precisionCeilingName( sys.precision );
        int               sel = 0;
        for ( int i = 0; i < (int)precisions.size(); ++i )
            if ( cur == precisions[(std::size_t)i] ) { sel = i; break; }

        formLabel( "Precision" );
        if ( !items.empty() && segmentedSingle( "##setup_precision", items.data(), (int)items.size(), sel ) && d )
            setInSetup( sys, *d, ParamValue{ precisions[(std::size_t)sel] } );
        formRowEnd();
    }

    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--backend" );

        ImGui::SetCursorPosX( formLeft() );
        ImGui::TextDisabled( "Backend" );
        int         columns = 1;
        const float card_w  = cardRowLayout( 175.f, columns );
        int         index   = 0;
        for ( const auto& b : BackendRegistry::all() ) {
            const std::string name( b.name );
            const ImVec4      color = Theme::accent();

            std::string subtitle;
            if ( Compute::Device::count( name ) <= 0 ) {
                subtitle = "no device";
            } else {
                const auto info = Compute::Device::info( name, 0 );
                for ( const auto& dd : info.details )
                    if ( dd.first == "Driver Version" ) { subtitle = "Driver " + dd.second; break; }
                if ( subtitle.empty() ) subtitle = BackendRegistry::precisionString( b );
            }

            if ( index++ % columns != 0 ) ImGui::SameLine();

            const bool sel = ( sys.backend == name );
            if ( selectCard( ( name + "##setup_backend_" + name ).c_str(), subtitle.c_str(), sel, sel,
                             color, BackendRegistry::precisionString( b ).c_str(), card_w ) ) {
                if ( d && !sel ) setInSetup( sys, *d, ParamValue{ name } );
            }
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

}

#endif
