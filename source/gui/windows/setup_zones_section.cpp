/**
 * @file setup_zones_section.cpp
 * @brief The Refinement zones section of the Properties Grid tab and the staging helpers the Zone tool shares with it.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "solver/solver.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr const char* kFactorLabels[Zones::kMaxZoneLevel] = { "x2", "x4", "x8", "x16", "x32", "x64" }; ///< Refinement factor of each level.
constexpr int         kAutoFactors                        = 3;                                         ///< The auto generator offers x2, x4 and x8.

/**
 * @brief Two integer fields side by side in one row body.
 * @param[in] id [const char*] Id prefix of the two fields.
 * @param[in,out] a [int&] First value.
 * @param[in,out] b [int&] Second value.
 * @param[in] width [float] Width of the row body.
 * @return [bool] true when either value changed.
 */
bool intPair( const char* id, int& a, int& b, float width ) {
    const float gap = Layout::px( 6.f );
    const float fw  = std::max( 1.f, ( width - gap ) * 0.5f );
    bool        changed = intField( ( std::string( id ) + "_a" ).c_str(), a, fw, -1000000, 1000000 );
    ImGui::SameLine( 0.f, gap );
    changed |= intField( ( std::string( id ) + "_b" ).c_str(), b, fw, -1000000, 1000000 );
    return changed;
}

/**
 * @brief Two number fields side by side in one row body.
 * @param[in] id [const char*] Id prefix of the two fields.
 * @param[in,out] a [double&] First value.
 * @param[in,out] b [double&] Second value.
 * @param[in] width [float] Width of the row body.
 * @param[in] opts [const NumberOpts&] Options of both fields.
 * @return [bool] true when either value changed.
 */
bool numberPair( const char* id, double& a, double& b, float width, const NumberOpts& opts ) {
    const float gap = Layout::px( 6.f );
    const float fw  = std::max( 1.f, ( width - gap ) * 0.5f );
    bool        changed = numberField( ( std::string( id ) + "_a" ).c_str(), a, fw, opts );
    ImGui::SameLine( 0.f, gap );
    changed |= numberField( ( std::string( id ) + "_b" ).c_str(), b, fw, opts );
    return changed;
}

}

ZoneStaging& SetupWindow::zoneStaging( GuiContext& ctx ) {
    const int frame = ImGui::GetFrameCount();
    if ( frame == zone_staging_frame_ ) return zone_staging_;
    zone_staging_frame_ = frame;

    const double now = ImGui::GetTime();
    if ( ctx.mode == AppMode::Setup ) {
        zone_composed_ = composeStaged( ctx );
    } else if ( zone_composed_.empty() || now - zone_composed_time_ >= ZoneStaging::kContextInterval ) {
        zone_composed_      = composeStaged( ctx );
        zone_composed_time_ = now;
    }
    zone_staging_.update( zone_composed_, ctx.setup.staged["--zone"], Zones::formatZoneLines( ctx.system().zones ), now, ctx.capturing );
    return zone_staging_;
}

void SetupWindow::stageZones( GuiContext& ctx, const std::vector<Zones::Zone>& zones ) {
    ctx.setup.staged["--zone"] = Zones::formatZoneLines( zones );
}

bool SetupWindow::commitZones( GuiContext& ctx, const std::vector<Zones::Zone>& requested ) {
    zone_apply_error_.clear();
    const bool live = ctx.mode == AppMode::Running && ctx.hasSolver();
    const std::vector<Zones::Zone> zones = SystemParameters::mergeZones( requested, live ? ctx.system().zoneGrid() : zoneStaging( ctx ).grid() );
    if ( ctx.mode != AppMode::Running || !ctx.hasSolver() ) {
        stageZones( ctx, zones );
        return true;
    }
    if ( ctx.system().zones == zones ) {
        stageZones( ctx, zones );
        return true;
    }

    std::string error;
    bool        refused = false;
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        if ( !pause.confirmed() ) {
            error   = "The solver could not be paused in time.";
            refused = true;
        } else {
            const auto display = ctx.solver_ctl.displayLock();
            try {
                ctx.solver().setZones( zones );
                ctx.timeline_recorder.record( EventCategory::Parameter, "--zone", Zones::formatZoneLines( ctx.system().zones ), ctx.system().iteration, ctx.system().p.t );
            } catch ( const Zones::ZoneError& e ) {
                error = e.what();
            } catch ( const std::exception& e ) {
                error   = e.what();
                refused = true;
            }
        }
    }
    if ( error.empty() ) {
        stageZones( ctx, ctx.system().zones );
        return true;
    }
    zone_apply_error_ = error;
    if ( refused ) {
        stageZones( ctx, zones );
        error += " The zones are staged; restart to apply them.";
    }
    ctx.notifications.push( NotificationLevel::Warning, "Refinement zones", error );
    return !refused;
}

int SetupWindow::stagedZoneSubsteps( GuiContext& ctx ) {
    return ctx.setup.systemSwitchStaged( ctx.system().system_name ) ? 0 : zoneStaging( ctx ).substeps();
}

void SetupWindow::renderZoneRestart( GuiContext& ctx ) {
    if ( ctx.mode != AppMode::Running || zone_live_pending_ || ctx.setup.systemSwitchStaged( ctx.system().system_name ) ) return;
    ZoneStaging& zs = zoneStaging( ctx );
    if ( !zs.contextOk() || !zs.differsFromRunning() ) return;
    if ( !zone_apply_error_.empty() ) callout( CalloutKind::Warning, zone_apply_error_.c_str() );

    int added = 0, removed = 0;
    for ( const Zones::Zone& z : zs.zones() )
        if ( !zs.isRunning( z ) ) ++added;
    for ( const Zones::Zone& z : zs.runningZones() )
        if ( std::find( zs.zones().begin(), zs.zones().end(), z ) == zs.zones().end() ) ++removed;
    const std::string head = "Zones changed: " + std::to_string( added ) + " added, " + std::to_string( removed ) + " removed";
    const bool        ready = zs.validated() && zs.error().empty() && !ctx.launch_busy;

    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::withAlpha( Theme::warning(), 0.10f ) );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::withAlpha( Theme::warning(), 0.55f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, Layout::px( Layout::kRadius ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.f );
    ImGui::BeginChild( "##zone_restart_bar", ImVec2( 0.f, Layout::px( 84.f ) ), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar );
    ImGui::TextColored( Theme::warning(), "%s", head.c_str() );
    {
        ScopedUiFont f( UiFont::Small );
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
        ImGui::TextUnformatted( "The running simulation did not take these zones. Dashed outlines show them; they apply after a restart." );
        ImGui::PopStyleColor();
    }
    {
        ScopedDisabled lock( !ready );
        if ( buttonPrimary( ( std::string( Icon::kRestart ) + "  Restart with new zones##zone_restart" ).c_str() ) ) {
            ctx.pending_launch = composeStaged( ctx );
        }
    }
    if ( !ready && ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
        tooltipRich( "Restart with new zones", nullptr,
                     ctx.launch_busy ? "A launch is already in progress." : zs.validated() ? "Fix the zone errors first." : "Checking the zones." );
    else if ( ImGui::IsItemHovered() )
        tooltipRich( "Restart with new zones", "Stops this run and launches a new one with the staged zones. The run starts again from its initial state; panels and results of this run are kept as results." );
    ImGui::SameLine();
    if ( buttonSecondary( ( std::string( Icon::kDiscard ) + "  Discard##zone_discard" ).c_str() ) ) {
        ctx.setup.staged["--zone"] = Zones::formatZoneLines( ctx.system().zones );
        zone_apply_error_.clear();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar( 2 );
    ImGui::PopStyleColor( 2 );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
}

void SetupWindow::renderZones( GuiContext& ctx ) {
    if ( ctx.setup.systemSwitchStaged( ctx.system().system_name ) ) {
        callout( CalloutKind::Info, kZonesDroppedOnSwitch );
        return;
    }
    ZoneStaging& zs = zoneStaging( ctx );
    if ( !zs.contextOk() ) {
        const std::string why = "Zones cannot be edited: the staged configuration does not parse. " + zs.contextError();
        callout( CalloutKind::Warning, why.c_str() );
        return;
    }

    const bool                     running = ctx.mode == AppMode::Running;
    const Zones::GridSpec&         grid    = zs.grid();
    const double                   dx0     = Zones::cellSpacing( grid, 0, 0 ), dy0 = Zones::cellSpacing( grid, 1, 0 );
    std::vector<Zones::Zone>       list    = zs.zones();
    bool                           changed = false;
    int                            erase   = -1;

    if ( zone_live_pending_ && running && !ImGui::IsAnyItemActive() ) {
        zone_live_pending_ = false;
        commitZones( ctx, zs.zones() );
    }
    renderZoneRestart( ctx );
    callout( CalloutKind::Info, running ? "Experimental. A zone is a rectangle of the grid computed at x2, x4, x8 resolution with substeps. "
                                          "A zone needs zones of the next coarser level around it. Edits apply to the running simulation, which keeps its state."
                                        : "Experimental. A zone is a rectangle of the grid computed at x2, x4, x8 resolution with substeps. "
                                          "A zone needs zones of the next coarser level around it." );

    propertyRow( "Rectangles in", { nullptr, RowState::Normal, "Edit the rectangles in base cells (end exclusive) or as centre and size in micrometres, snapped outward to base cells." },
                 [&]( float w ) {
                     const char* units[] = { "cells", Unit::kUm };
                     int         idx     = zone_unit_um_ ? 1 : 0;
                     if ( !choice( "##zone_unit", units, 2, idx, w ) ) return false;
                     zone_unit_um_ = idx == 1;
                     return false;
                 } );

    for ( int i = 0; i < (int)list.size(); ++i ) {
        Zones::Zone& z = list[(std::size_t)i];
        ImGui::PushID( i );
        const std::string cost = zs.zoneCost( z );
        RowOpts           head;
        head.state = running && !zs.isRunning( zs.zones()[(std::size_t)i] ) ? RowState::Staged : RowState::Normal;
        head.desc  = cost.empty() ? nullptr : cost.c_str();
        changed |= propertyRow( ( "Zone " + std::to_string( i + 1 ) ).c_str(), head, [&]( float w ) {
            const float bw  = Layout::fieldH();
            const float gap = Layout::px( 6.f );
            int         idx = std::clamp( z.level, 1, Zones::kMaxZoneLevel ) - 1;
            const bool  c   = choice( "##zlevel", kFactorLabels, Zones::kMaxZoneLevel, idx, std::max( 1.f, w - bw - gap ) );
            if ( c ) z.level = idx + 1;
            ImGui::SameLine( 0.f, gap );
            if ( buttonIcon( "##zdel", Icon::kDelete, "Delete this zone" ) ) erase = i;
            return c;
        } );

        RowOpts rect;
        rect.state = head.state;
        if ( !zone_unit_um_ ) {
            rect.unit = "cells";
            rect.desc = "First column and row of the zone.";
            changed |= propertyRow( "From", rect, [&]( float w ) { return intPair( "##zfrom", z.x0, z.y0, w ); } );
            rect.desc = "End column and row, exclusive: the zone covers [from, to).";
            changed |= propertyRow( "To", rect, [&]( float w ) { return intPair( "##zto", z.x1, z.y1, w ); } );
        } else {
            Zones::ZoneExtent e = Zones::zoneExtent( grid, z );
            rect.unit           = Unit::kUm;
            NumberOpts pos;
            pos.speed = (float)std::min( dx0, dy0 );
            pos.fmt   = "%.4g";
            NumberOpts size = pos;
            size.min        = std::min( dx0, dy0 );
            size.max        = 2.0 * std::max( grid.Lx, grid.Ly );
            bool moved      = false;
            rect.desc       = "Centre of the zone.";
            moved |= propertyRow( "Centre", rect, [&]( float w ) { return numberPair( "##zcentre", e.x, e.y, w, pos ); } );
            rect.desc = "Full width and height of the zone, snapped outward to whole base cells.";
            moved |= propertyRow( "Size", rect, [&]( float w ) { return numberPair( "##zsize", e.w, e.h, w, size ); } );
            if ( moved ) {
                try {
                    z       = Zones::zoneFromExtent( grid, z.level, e );
                    changed = true;
                } catch ( const Zones::ZoneError& ) {
                }
            }
        }
        if ( zs.validated() && zs.errorZone() == i ) callout( CalloutKind::Warning, zs.error().c_str() );
        ImGui::PopID();
    }
    if ( list.empty() ) valueRow( "Zones", "none", nullptr, "Without zones the grid runs unrefined." );

    {
        propertyRow( "Add zone", { nullptr, RowState::Normal, "Adds a zone of the chosen factor around the middle of the grid, as large as the region allows." }, [&]( float w ) {
            const float bw  = Layout::px( 74.f );
            const float gap = Layout::px( 6.f );
            int         idx = std::clamp( zone_add_level_, 1, Zones::kMaxZoneLevel ) - 1;
            if ( choice( "##zadd_level", kFactorLabels, Zones::kMaxZoneLevel, idx, std::max( 1.f, w - bw - gap ) ) ) zone_add_level_ = idx + 1;
            ImGui::SameLine( 0.f, gap );
            const bool available = zs.levelAvailable( zone_add_level_ );
            ImGui::BeginDisabled( !available );
            const bool pressed = buttonSecondary( ( std::string( Icon::kAdd ) + "  Add##zone_add" ).c_str(), ImVec2( bw, 0.f ) );
            ImGui::EndDisabled();
            if ( !available && ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                tooltipRich( "Add zone", nullptr, ( "Needs a " + std::string( kFactorLabels[zone_add_level_ - 2] ) + " zone first." ).c_str() );
            if ( pressed ) {
                const Zones::AllowedRegion& region = zs.allowed( zone_add_level_ );
                int cx = 0, cy = 0;
                if ( region.nearestCell( grid.nx / 2, grid.ny / 2, cx, cy ) ) {
                    const int half = std::max( 2, std::min( grid.nx, grid.ny ) / 8 );
                    list.push_back( region.fit( Zones::Zone{ zone_add_level_, cx, cy, cx + 1, cy + 1 }, cx - half, cy - half, cx + half, cy + half ) );
                    changed = true;
                } else {
                    ctx.notifications.push( NotificationLevel::Warning, "Refinement zones",
                                            "There is no room for a " + std::string( kFactorLabels[zone_add_level_ - 1] ) +
                                                " zone: it must lie inside the zones of the next coarser level and keep away from the walls." );
                }
            }
            return false;
        } );
    }

    if ( subSectionBegin( "##sub_zone_auto", Icon::kGenerate, "Auto generator", false ) ) {
        propertyRow( "Finest factor", { nullptr, RowState::Normal, "Finest level of the stacks: x2 to this factor, nested around every localized envelope (pulse, pump, potential, initial state)." },
                     [&]( float w ) {
                         int idx = std::clamp( zone_auto_.level, 1, kAutoFactors ) - 1;
                         if ( choice( "##zauto_level", kFactorLabels, kAutoFactors, idx, w ) ) zone_auto_.level = idx + 1;
                         return false;
                     } );
        NumberOpts core;
        core.min = 0.05;
        core.max = 100.0;
        core.fmt = "%.3g";
        propertyRow( "Core", { "\xC3\x97 width", RowState::Normal, "Half-width of the finest zone as a multiple of the envelope width (pos +- core * width)." },
                     [&]( float w ) { return numberField( "##zauto_core", zone_auto_.core, w, core ); } );
        propertyRow( "Margin", { "cells", RowState::Normal, "Extra base cells on every side of each coarser zone, on top of the nesting distance." },
                     [&]( float w ) { return intField( "##zauto_margin", zone_auto_.margin, w, 0, 100000 ); } );
        propertyRow( "Min", { "cells", RowState::Normal, "The finest zone spans at least this many base cells per axis (0: no limit)." },
                     [&]( float w ) { return intField( "##zauto_min", zone_auto_.min_cells, w, 0, 100000 ); } );
        propertyRow( "Max", { "cells", RowState::Normal, "The finest zone spans at most this many base cells per axis (0: no limit)." },
                     [&]( float w ) { return intField( "##zauto_max", zone_auto_.max_cells, w, 0, 100000 ); } );
        RowOpts gen;
        gen.span = true;
        gen.desc = "Replaces the zone list with the generated stacks. The result stays editable.";
        if ( propertyRow( "Generate", gen, [&]( float ) {
            if ( !buttonSecondary( ( std::string( Icon::kGenerate ) + "  Generate zones##zone_generate" ).c_str() ) ) return false;
            Zones::ZoneRequest request = zone_auto_;
            if ( request.max_cells > 0 ) request.max_cells = std::max( request.max_cells, std::max( request.min_cells, 1 ) );
            Zones::ZoneResolution result;
            try {
                if ( !zs.generate( request, result ) ) return false;
            } catch ( const std::exception& e ) {
                result.warnings.push_back( e.what() );
            }
            zone_notes_    = result.notes;
            zone_warnings_ = result.warnings;
            if ( result.zones.empty() ) {
                zone_warnings_.push_back( "No zone was generated; the zone list is unchanged." );
                return false;
            }
            list = result.zones;
            return true;
        } ) )
            changed = true;
        for ( const std::string& n : zone_notes_ ) callout( CalloutKind::Info, n.c_str() );
        for ( const std::string& n : zone_warnings_ ) callout( CalloutKind::Warning, n.c_str() );
        subSectionEnd();
    }

    if ( !list.empty() ) {
        if ( !zs.validated() ) {
            ImGui::TextDisabled( "Checking the zones..." );
        } else if ( !zs.error().empty() ) {
            if ( zs.errorZone() < 0 ) callout( CalloutKind::Warning, zs.error().c_str() );
            else callout( CalloutKind::Warning, "A zone is invalid; see the row above. The zones cannot be launched until it is fixed." );
        } else {
            callout( CalloutKind::Success, "The zones are valid." );
            if ( !zs.summary().empty() ) {
                ScopedUiFont f( UiFont::Small );
                ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
                ImGui::TextWrapped( "%s", zs.summary().c_str() );
                ImGui::PopStyleColor();
            }
        }
    }

    if ( erase >= 0 ) {
        list.erase( list.begin() + erase );
        changed = true;
    }
    if ( changed ) {
        stageZones( ctx, list );
        zone_live_pending_ = running;
    }
}

}

#endif
