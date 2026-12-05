/**
 * @file setup_configure_sections.cpp
 * @brief Setup window custom rows: system picker, workspace, grid pairs, boundary, backend and device.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <cmath>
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
#include "gui/widgets/kit.hpp"
#include "gui/windows/detail/property_rows.hpp"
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
 * @brief Reads a staged two-value flag as numbers.
 * @param[in] value [const std::string&] Staged text, e.g. "256 256".
 * @param[out] out [double (&)[2]] Receives both values; 0 for a missing token.
 */
void readPair( const std::string& value, double ( &out )[2] ) {
    std::string a, b;
    splitPair( value, a, b );
    out[0] = std::strtod( a.c_str(), nullptr );
    out[1] = std::strtod( b.c_str(), nullptr );
}

/**
 * @brief Draws one axis of `--boundary` as a row: the condition kind and, where the kind has one, its value.
 * @param[in] axis [const char*] Axis name, "X" or "Y"; used in the label.
 * @param[in,out] spec [BoundarySpec&] Condition of the axis; edited in place.
 * @param[in] state [RowState] Row state.
 * @param[in] tooltip [const char*] Tooltip of the row, or null for none.
 * @return [bool] true when the kind or the value changed.
 */
bool boundaryAxisRow( const char* axis, BoundarySpec& spec, RowState state, const char* tooltip ) {
    static const BoundaryKind kKinds[] = { BoundaryKind::Zero, BoundaryKind::Periodic, BoundaryKind::Absorber,
                                           BoundaryKind::Dirichlet, BoundaryKind::Neumann };
    static const char* const  kNames[] = { "zero", "periodic", "absorber", "dirichlet", "neumann" };
    const std::string         label    = std::string( "Boundary " ) + axis;

    int cur = 0;
    for ( int i = 0; i < 5; ++i )
        if ( kKinds[i] == spec.kind ) cur = i;
    const bool has_value = spec.kind == BoundaryKind::Absorber || spec.kind == BoundaryKind::Dirichlet ||
                           spec.kind == BoundaryKind::Neumann;

    RowOpts o;
    o.state = state;
    o.desc  = tooltip;
    o.span  = true;
    bool changed = false;
    propertyRow( label.c_str(), o, [&]( float w ) {
        const float gap  = Layout::px( 8.f );
        const float kind_w = has_value ? ( w - gap ) * 0.55f : w;
        int         idx  = cur;
        if ( choice( "##kind", kNames, 5, idx, kind_w ) && idx != cur ) {
            spec.kind = kKinds[idx];
            changed   = true;
        }
        if ( !has_value ) return changed;
        ImGui::SameLine( 0.f, gap );
        NumberOpts n;
        if ( spec.kind == BoundaryKind::Absorber ) {
            double c = (double)spec.absorber;
            n.min = 0.0;
            n.max = 1.0;
            n.speed = 0.005f;
            n.fmt = "%.3f";
            if ( numberField( "##value", c, w - kind_w - gap, n ) ) {
                spec.absorber = (Type::real)c;
                changed       = true;
            }
        } else {
            double v = (double)spec.value;
            n.min = -1e9;
            n.max = 1e9;
            n.speed = 0.01f;
            n.fmt = "%.4g";
            if ( numberField( "##value", v, w - kind_w - gap, n ) ) {
                spec.value = (Type::real)v;
                changed    = true;
            }
        }
        return changed;
    } );
    return changed;
}

}

void SetupWindow::renderSystemCards( GuiContext& ctx ) {
    System::SystemCatalog& cat    = ctx.catalog;
    const std::string      active = ctx.system().system_name;
    const bool             locked = ctx.mode == AppMode::Running;

    {
        ScopedDisabled lock( locked );
        int         columns = 1;
        const float card_w  = cardRowLayout( 210.f, columns );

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

        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
        if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Load file...##setup_system_load" ).c_str() ) ) {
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
    if ( locked && ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
        tooltipRich( "System", nullptr, "Applies at next launch. Stop the run to change it." );

    const std::string staged     = ctx.setup.selected_system;
    const int         staged_idx = cat.indexOf( staged );

    if ( staged_idx >= 0 && !cat.entries()[(std::size_t)staged_idx].valid )
        callout( CalloutKind::Warning, cat.entries()[(std::size_t)staged_idx].error.c_str() );
    if ( !ctx.setup.system_error.empty() ) callout( CalloutKind::Warning, ctx.setup.system_error.c_str() );

    if ( staged_idx >= 0 && !staged.empty() && staged != active ) {
        const std::string note = "Selected: " + staged + ". Launch to switch the system.";
        callout( CalloutKind::Info, note.c_str() );
    }
}

void SetupWindow::renderWorkspace( GuiContext& ctx ) {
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

    const std::string desc = "Everything this session writes lives under this folder (--path). Each launch gets its own " +
                             sys.filehandler.workspacePath + "run_NNN/ subfolder; saved layouts and configs stay at the workspace root.";
    RowOpts o;
    o.state = launchOnlyState( ctx );
    o.desc  = desc.c_str();
    o.span  = true;
    propertyRow( "Workspace", o, [&]( float w ) {
        const float browse = Layout::fieldH();
        ImGui::SetNextItemWidth( std::max( 1.f, w - browse - Layout::px( 8.f ) ) );
        if ( ImGui::InputText( "##setup_workspace", workspace_buf_, sizeof( workspace_buf_ ), ImGuiInputTextFlags_EnterReturnsTrue ) )
            commit();
        ImGui::SameLine( 0.f, Layout::px( 8.f ) );
        if ( buttonIcon( "##setup_ws_browse", Icon::kOpen, "Browse for a folder" ) ) {
            const std::string picked = pickDirectoryPath( sys.filehandler.workspacePath );
            if ( !picked.empty() ) {
                std::strncpy( workspace_buf_, picked.c_str(), sizeof( workspace_buf_ ) - 1 );
                workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
                commit();
            }
        }
        return false;
    } );
}

void SetupWindow::renderGridRow( GuiContext& ctx, CustomRow row ) {
    auto&           staged = ctx.setup.staged;
    const RowState  state  = launchOnlyState( ctx );
    double          n[2], l[2];
    readPair( staged["--N"], n );
    readPair( staged["--L"], l );

    const auto tooltipOf = []( const char* key ) {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( key );
        return d ? d->tooltip : nullptr;
    };
    const auto writeN = [&]() {
        staged["--N"] = std::to_string( std::llround( n[0] ) ) + " " + std::to_string( std::llround( n[1] ) );
    };
    const auto writeL = [&]() { staged["--L"] = formatRealShort( l[0] ) + " " + formatRealShort( l[1] ); };

    RowOpts o;
    o.state = state;
    o.unit  = Unit::kUm;

    if ( row == CustomRow::GridPoints ) {
        o.unit = nullptr;
        o.desc = tooltipOf( "--N" );
        propertyRow( "Points", o, [&]( float w ) {
            NumberOpts opts;
            opts.min   = 2.0;
            opts.max   = 1e7;
            opts.speed = 1.f;
            opts.fmt   = "%.0f";
            const bool changed = pairField( "##points", n[0], n[1], grid_link_, w, opts );
            if ( changed ) writeN();
            return changed;
        } );
    } else if ( row == CustomRow::GridSpacing ) {
        o.desc = "Distance between neighbouring points: L / (N - 1). Editing it rewrites the size and keeps the number of points.";
        double d[2] = { n[0] > 1 ? l[0] / ( n[0] - 1 ) : l[0], n[1] > 1 ? l[1] / ( n[1] - 1 ) : l[1] };
        propertyRow( "Spacing", o, [&]( float w ) {
            NumberOpts opts;
            opts.min = 1e-9;
            opts.max = 1e9;
            opts.fmt = "%.6g";
            const bool changed = pairField( "##spacing", d[0], d[1], spacing_link_, w, opts );
            if ( changed ) {
                l[0] = std::max( 1.0, n[0] - 1 ) * d[0];
                l[1] = std::max( 1.0, n[1] - 1 ) * d[1];
                writeL();
            }
            return changed;
        } );
    } else {
        o.desc = tooltipOf( "--L" );
        propertyRow( "Size", o, [&]( float w ) {
            NumberOpts opts;
            opts.min = 1e-9;
            opts.max = 1e9;
            opts.fmt = "%.6g";
            const bool changed = pairField( "##size", l[0], l[1], system_link_, w, opts );
            if ( changed ) writeL();
            return changed;
        } );
    }
}

void SetupWindow::renderBoundary( GuiContext& ctx ) {
    static ClauseDraft draft;

    const ParameterDescriptor* d     = ParameterRegistry::findParameter( "--boundary" );
    std::string&               value = ctx.setup.staged["--boundary"];
    SystemParameters&          s     = stagedClauseDraft( draft, "--boundary", value, &SystemParameters::parseBoundaryClause );
    const RowState             state = launchOnlyState( ctx );

    bool changed = boundaryAxisRow( "X", s.p.boundary_x, state, d ? d->tooltip : nullptr );
    if ( boundaryAxisRow( "Y", s.p.boundary_y, state, d ? d->tooltip : nullptr ) ) changed = true;

    if ( changed ) {
        value = s.p.boundary_x == s.p.boundary_y
                    ? formatBoundarySpec( s.p.boundary_x )
                    : formatBoundarySpec( s.p.boundary_x ) + " " + formatBoundarySpec( s.p.boundary_y );
        draft.text = value;
    }
}

void SetupWindow::renderBackend( GuiContext& ctx ) {
    auto&                      sys = ctx.system();
    const ParameterDescriptor* d   = ParameterRegistry::findParameter( "--backend" );
    if ( !d ) return;

    std::vector<std::string> names;
    std::string              desc;
    for ( const auto& b : BackendRegistry::all() ) {
        names.emplace_back( b.name );
        std::string detail = names.back() + ": ";
        if ( Compute::Device::count( names.back() ) <= 0 ) {
            detail += "no device";
        } else {
            const auto info = Compute::Device::info( names.back(), 0 );
            std::string driver;
            for ( const auto& dd : info.details )
                if ( dd.first == "Driver Version" ) { driver = "driver " + dd.second; break; }
            detail += driver.empty() ? BackendRegistry::precisionString( b ) : driver;
        }
        desc += ( desc.empty() ? "" : "\n" ) + detail;
    }
    std::vector<const char*> items;
    for ( const auto& n : names ) items.push_back( n.c_str() );
    int sel = 0;
    for ( int i = 0; i < (int)names.size(); ++i )
        if ( names[(std::size_t)i] == sys.backend ) sel = i;

    RowOpts o;
    o.state = launchOnlyState( ctx );
    o.desc  = desc.c_str();
    propertyRow( "Backend", o, [&]( float w ) {
        if ( items.empty() || !choice( "##setup_backend", items.data(), (int)items.size(), sel, w ) || names[(std::size_t)sel] == sys.backend ) return false;
        ctx.windows.parameters.propose( ctx, *d, ParamValue{ names[(std::size_t)sel] } );
        return true;
    } );
}

void SetupWindow::renderDevice( GuiContext& ctx ) {
    auto&                      sys = ctx.system();
    const ParameterDescriptor* d   = ParameterRegistry::findParameter( "--gpu" );
    const int                  n   = Compute::Device::count( sys.backend );
    if ( !d ) return;

    if ( n <= 0 ) {
        placeholderRow( "Device", "", ( "No " + sys.backend + " devices visible." ).c_str() );
        return;
    }
    std::vector<std::string> labels;
    for ( int i = 0; i < n; ++i ) labels.push_back( std::to_string( i ) + " - " + Compute::Device::info( sys.backend, i ).name );
    std::vector<const char*> items;
    for ( const auto& l : labels ) items.push_back( l.c_str() );

    int sel = ( sys.cuda_device >= 0 && sys.cuda_device < n ) ? sys.cuda_device : 0;
    const std::string desc = Compute::Device::info( sys.backend, sel ).description;

    RowOpts o;
    o.state = launchOnlyState( ctx );
    o.desc  = desc.c_str();
    propertyRow( "Device", o, [&]( float w ) {
        if ( !choice( "##setup_gpu", items.data(), n, sel, w ) || sel == sys.cuda_device ) return false;
        ctx.windows.parameters.propose( ctx, *d, ParamValue{ sel } );
        return true;
    } );
}

}

#endif
