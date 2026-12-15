/**
 * @file matrix_panel_zone_tool.cpp
 * @brief The Zone tool of the 2D matrix panel: staged zone outlines, allowed-region highlight, draw / select / move / resize / delete with a dashed drag preview and the commit on release.
 */

#ifdef SFML_RENDER

#include "gui/panels/zone_tool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/render/zone_view.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/setup_window.hpp"
#include "gui/windows/window_registry.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr float kHandlePx = 6.f; ///< Distance in pixels from a zone edge at which a press grabs the edge.
constexpr float kDragPx   = 4.f; ///< Pointer travel in pixels below which a press on empty image is a click, not a new zone.

/**
 * @brief Maps between screen positions and base cells of the displayed image.
 * The image shows the `nx` x `ny` base cells with row 0 at the bottom; `edgeX(e)` is the screen x of the line between column `e - 1` and `e`.
 */
struct Geometry {
    const ZoneToolView& v;  ///< Frame geometry.
    int                 nx; ///< Base columns.
    int                 ny; ///< Base rows.

    /**
     * @brief Screen x of an image fraction.
     * @param[in] f [double] Fraction of the image width.
     * @return [float] Screen x.
     */
    float xOf( double f ) const { return v.img_cursor.x + ( ( (float)f - v.p.pan_u ) / v.uv_size ) * v.img_size.x; }
    /**
     * @brief Screen y of an image fraction measured from the top.
     * @param[in] f [double] Fraction of the image height, 0 at the top.
     * @return [float] Screen y.
     */
    float yOf( double f ) const { return v.img_cursor.y + ( ( (float)f - v.p.pan_v ) / v.uv_size ) * v.img_size.y; }
    /**
     * @brief Screen x of a column edge.
     * @param[in] e [int] Edge index, `0..nx`.
     * @return [float] Screen x.
     */
    float edgeX( int e ) const { return xOf( (double)e / nx ); }
    /**
     * @brief Screen y of a row edge.
     * @param[in] e [int] Edge index counted from the bottom, `0..ny`.
     * @return [float] Screen y.
     */
    float edgeY( int e ) const { return yOf( 1.0 - (double)e / ny ); }
    /**
     * @brief Image fraction along x under a screen x.
     * @param[in] sx [float] Screen x.
     * @return [double] Fraction of the image width.
     */
    double fracX( float sx ) const { return v.p.pan_u + ( sx - v.img_cursor.x ) / v.img_size.x * v.uv_size; }
    /**
     * @brief Image fraction along y under a screen y, from the top.
     * @param[in] sy [float] Screen y.
     * @return [double] Fraction of the image height.
     */
    double fracY( float sy ) const { return v.p.pan_v + ( sy - v.img_cursor.y ) / v.img_size.y * v.uv_size; }
    /**
     * @brief Base column under a screen x.
     * @param[in] sx [float] Screen x.
     * @return [int] Column clamped into the grid.
     */
    int cellX( float sx ) const { return std::clamp( (int)std::floor( fracX( sx ) * nx ), 0, nx - 1 ); }
    /**
     * @brief Base row under a screen y.
     * @param[in] sy [float] Screen y.
     * @return [int] Row clamped into the grid.
     */
    int cellY( float sy ) const { return std::clamp( (int)std::floor( ( 1.0 - fracY( sy ) ) * ny ), 0, ny - 1 ); }
    /**
     * @brief Column edge nearest to a screen x.
     * @param[in] sx [float] Screen x.
     * @return [int] Edge index in `[0, nx]`.
     */
    int nearestEdgeX( float sx ) const { return std::clamp( (int)std::lround( fracX( sx ) * nx ), 0, nx ); }
    /**
     * @brief Row edge nearest to a screen y.
     * @param[in] sy [float] Screen y.
     * @return [int] Edge index in `[0, ny]`.
     */
    int nearestEdgeY( float sy ) const { return std::clamp( (int)std::lround( ( 1.0 - fracY( sy ) ) * ny ), 0, ny ); }
    /**
     * @brief Screen rectangle of a base-cell rectangle.
     * @param[in] z [const Zones::Zone&] Rectangle.
     * @param[out] p0 [ImVec2&] Top-left corner.
     * @param[out] p1 [ImVec2&] Bottom-right corner.
     */
    void rect( const Zones::Zone& z, ImVec2& p0, ImVec2& p1 ) const {
        p0 = ImVec2( edgeX( z.x0 ), edgeY( z.y1 ) );
        p1 = ImVec2( edgeX( z.x1 ), edgeY( z.y0 ) );
    }
};

/**
 * @brief Whether a zone lies inside the domain, so the tool may move and resize it (a zone that wraps a periodic edge is edited in the list).
 * @param[in] z [const Zones::Zone&] Zone.
 * @param[in] g [const Geometry&] Grid size.
 * @return [bool] true when the rectangle is inside `[0, nx] x [0, ny]`.
 */
bool editable( const Zones::Zone& z, const Geometry& g ) { return z.x0 >= 0 && z.y0 >= 0 && z.x1 <= g.nx && z.y1 <= g.ny; }

/**
 * @brief Which edges of a zone the pointer is on.
 * @param[in] g [const Geometry&] Geometry.
 * @param[in] z [const Zones::Zone&] Zone.
 * @param[in] m [ImVec2] Pointer position.
 * @return [int] Bit 0 first column edge, 1 end column edge, 2 first row edge, 3 end row edge; 0 when no edge is within kHandlePx.
 */
int edgeHit( const Geometry& g, const Zones::Zone& z, ImVec2 m ) {
    ImVec2 a, b;
    g.rect( z, a, b );
    if ( m.x < a.x - kHandlePx || m.x > b.x + kHandlePx || m.y < a.y - kHandlePx || m.y > b.y + kHandlePx ) return 0;
    int       e = 0;
    const float dl = std::fabs( m.x - a.x ), dr = std::fabs( m.x - b.x ), dt = std::fabs( m.y - a.y ), db = std::fabs( m.y - b.y );
    if ( std::min( dl, dr ) <= kHandlePx ) e |= dl <= dr ? 1 : 2;
    if ( std::min( dt, db ) <= kHandlePx ) e |= dt <= db ? 8 : 4;
    return e;
}

/**
 * @brief The mouse cursor that matches a set of grabbed edges.
 * @param[in] edges [int] Edge bits as returned by edgeHit().
 * @return [ImGuiMouseCursor] A resize cursor.
 */
ImGuiMouseCursor cursorFor( int edges ) {
    const bool x = ( edges & 3 ) != 0, y = ( edges & 12 ) != 0;
    if ( x && y ) return ( ( edges & 1 ) != 0 ) == ( ( edges & 8 ) != 0 ) ? ImGuiMouseCursor_ResizeNWSE : ImGuiMouseCursor_ResizeNESW;
    return x ? ImGuiMouseCursor_ResizeEW : ImGuiMouseCursor_ResizeNS;
}

/**
 * @brief Colour of a level as a packed draw-list colour.
 * @param[in] level [int] Refinement level.
 * @param[in] a [float] Alpha, or negative for the palette default.
 * @return [ImU32] The colour.
 */
ImU32 levelColor( int level, float a = -1.f ) { return ImGui::ColorConvertFloat4ToU32( Theme::zoneLevelColor( level, a ) ); }

/**
 * @brief Whether the staged grid is the one the run was started on.
 * @param[in] zs [const ZoneStaging&] Staged zones.
 * @param[in] sys [const SystemParameters&] The run's parameters.
 * @return [bool] true when the staged zones refer to the same base grid as the displayed image.
 */
bool sameGrid( const ZoneStaging& zs, const SystemParameters& sys ) {
    return zs.grid().nx == (int)sys.p.N_c && zs.grid().ny == (int)sys.p.N_r;
}

/**
 * @brief Draws the selection of an armed tool: a thick outline and eight handles.
 * @param[in] g [const Geometry&] Geometry.
 * @param[in] z [const Zones::Zone&] Selected zone.
 */
void drawSelection( const Geometry& g, const Zones::Zone& z ) {
    ImVec2 a, b;
    g.rect( z, a, b );
    ImDrawList* dl = g.v.dl;
    dl->AddRect( a, b, Theme::overlayU32( Theme::Overlay::GuideEdge, 0.9f ), 0.f, 0, 4.f );
    dl->AddRect( a, b, Theme::overlayU32( Theme::Overlay::Selection ), 0.f, 0, 2.f );
    if ( !editable( z, g ) ) return;
    const float xs[3] = { a.x, 0.5f * ( a.x + b.x ), b.x }, ys[3] = { a.y, 0.5f * ( a.y + b.y ), b.y };
    for ( int i = 0; i < 3; ++i )
        for ( int j = 0; j < 3; ++j ) {
            if ( i == 1 && j == 1 ) continue;
            const ImVec2 h0( xs[i] - 3.5f, ys[j] - 3.5f ), h1( xs[i] + 3.5f, ys[j] + 3.5f );
            dl->AddRectFilled( h0, h1, Theme::overlayU32( Theme::Overlay::Selection ) );
            dl->AddRect( h0, h1, Theme::overlayU32( Theme::Overlay::GuideEdge ), 0.f, 0, 1.f );
        }
}

/**
 * @brief Draws a label in the top-left corner of a rectangle.
 * @param[in] g [const Geometry&] Geometry.
 * @param[in] a [ImVec2] Top-left corner of the rectangle.
 * @param[in] text [const char*] Label.
 * @param[in] col [ImU32] Text colour.
 */
void drawLabel( const Geometry& g, ImVec2 a, const char* text, ImU32 col ) {
    const ImVec2 tsz = ImGui::CalcTextSize( text );
    const ImVec2 tp( std::max( a.x, g.v.img_cursor.x ) + 3.f, std::max( a.y, g.v.img_cursor.y ) + 2.f );
    g.v.dl->AddRectFilled( ImVec2( tp.x - 2.f, tp.y - 1.f ), ImVec2( tp.x + tsz.x + 2.f, tp.y + tsz.y + 1.f ), Theme::overlayU32( Theme::Overlay::Scrim ) );
    g.v.dl->AddText( tp, col, text );
}

/**
 * @brief Applies a planned zone move, or reports why it is rejected.
 * @param[in,out] ctx [GuiContext&] GUI context owning the zones and the notifications.
 * @param[in] plan [const ZoneMovePlan&] The planned move.
 * @return [bool] true when the moved list was applied.
 */
bool commitMovePlan( GuiContext& ctx, const ZoneMovePlan& plan ) {
    if ( !plan.ok() ) {
        ctx.notifications.push( NotificationLevel::Warning, "Refinement zones", plan.error );
        return false;
    }
    return ctx.windows.setup.commitZones( ctx, plan.zones );
}

}

void selectZone( ZoneToolState& state, const std::vector<Zones::Zone>& list, int index ) {
    const bool valid = index >= 0 && index < static_cast<int>( list.size() );
    state.selected   = valid ? index : -1;
    if ( valid ) state.selected_zone = list[static_cast<std::size_t>( index )];
}

void syncZoneSelection( ZoneToolState& state, const std::vector<Zones::Zone>& list ) {
    state.selected = resolveZoneSelection( list, state.selected, state.selected_zone );
}

void cancelZoneDrag( GuiContext& ctx, ZoneToolState& state ) {
    state.drag = ZoneToolState::Drag::None;
    ctx.windows.setup.zoneStaging( ctx ).dragging = false;
}

bool zoneToolAvailable( GuiContext& ctx, const MatrixPanel& p, const char*& why ) {
    if ( p.is_result || !ctx.matrices.validIndex( p.selected ) ) {
        why = "Needs a live matrix of a running simulation.";
        return false;
    }
    if ( p.fft_shift ) {
        why = "Not available with FFT shift: the zones are placed in the unshifted grid.";
        return false;
    }
    if ( ctx.setup.systemSwitchStaged( ctx.system().system_name ) ) {
        why = kZonesDroppedOnSwitch;
        return false;
    }
    ZoneStaging& zs = ctx.windows.setup.zoneStaging( ctx );
    if ( !zs.contextOk() ) {
        why = "The staged configuration does not parse; see the Refinement zones section in Properties > Grid.";
        return false;
    }
    if ( !sameGrid( zs, ctx.system() ) ) {
        why = "The staged grid differs from the running one. Restart with it first, or discard the grid edit.";
        return false;
    }
    return true;
}

bool deleteSelectedZone( GuiContext& ctx, ZoneToolState& state ) {
    std::vector<Zones::Zone> list = ctx.windows.setup.zoneStaging( ctx ).zones();
    syncZoneSelection( state, list );
    if ( state.selected < 0 || state.selected >= (int)list.size() ) return false;
    list.erase( list.begin() + state.selected );
    if ( !ctx.windows.setup.commitZones( ctx, list ) ) return false;
    selectZone( state, list, -1 );
    return true;
}

void drawStagedZones( const ZoneToolView& view ) {
    const MatrixPanel& p = view.p;
    if ( p.is_result || p.fft_shift ) return;
    ZoneStaging& zs = view.ctx.windows.setup.zoneStaging( view.ctx );
    if ( !zs.contextOk() || !sameGrid( zs, view.ctx.system() ) || view.ctx.setup.systemSwitchStaged( view.ctx.system().system_name ) ) return;
    const bool armed = p.zone_tool;
    if ( !armed && !( p.show_zones && zs.differsFromRunning() ) ) return;

    const Geometry g{ view, zs.grid().nx, zs.grid().ny };
    view.dl->PushClipRect( view.img_cursor, view.img_p1, true );
    for ( const Zones::Zone& z : zs.zones() ) {
        if ( zs.isRunning( z ) ) continue;
        ImVec2 a, b;
        g.rect( z, a, b );
        addDashedRect( view.dl, a, b, Theme::overlayU32( Theme::Overlay::GuideEdge, 0.8f ), 3.f, 7.f, 5.f );
        addDashedRect( view.dl, a, b, levelColor( z.level ), 1.5f, 7.f, 5.f );
        char label[24];
        std::snprintf( label, sizeof label, "x%d staged", 1 << z.level );
        drawLabel( g, a, label, levelColor( z.level ) );
    }
    if ( armed ) syncZoneSelection( view.p.zone, zs.zones() );
    if ( armed && p.zone.selected >= 0 && p.zone.selected < (int)zs.zones().size() && p.zone.drag == ZoneToolState::Drag::None )
        drawSelection( g, zs.zones()[(std::size_t)p.zone.selected] );
    view.dl->PopClipRect();
}

void zoneTool( const ZoneToolView& v ) {
    GuiContext&  ctx = v.ctx;
    ZoneToolState& st = v.p.zone;
    const char*  why  = nullptr;
    if ( !zoneToolAvailable( ctx, v.p, why ) ) {
        cancelZoneDrag( ctx, st );
        return;
    }

    const bool scripted_stage = !st.script_stage.empty();
    if ( scripted_stage ) {
        if ( st.script_commit ) {
            try {
                ctx.windows.setup.commitZones( ctx, Zones::parseZoneLines( st.script_stage ) );
            } catch ( const std::exception& e ) {
                ctx.notifications.push( NotificationLevel::Warning, "Refinement zones", e.what() );
            }
        } else {
            ctx.setup.staged["--zone"] = st.script_stage;
        }
        st.script_stage.clear();
    }
    ZoneStaging&                     zs   = ctx.windows.setup.zoneStaging( ctx );
    if ( !scripted_stage && st.script_move_index >= 0 ) {
        commitMovePlan( ctx, planZoneMove( zs.zones(), st.script_move_index, st.script_move_dx, st.script_move_dy, ctx.system().zoneGrid(), ctx.system().zoneRules() ) );
        st.script_move_index = -1;
    }
    const std::vector<Zones::Zone>&  list = zs.zones();
    const Geometry                   g{ v, zs.grid().nx, zs.grid().ny };
    st.level = std::clamp( st.level, 1, 3 );
    syncZoneSelection( st, list );
    const Zones::AllowedRegion& region   = zs.allowed( st.level );
    const bool                  level_ok = zs.levelAvailable( st.level );
    const bool                  down     = st.scripted || ImGui::IsMouseDown( ImGuiMouseButton_Left );
    const ImVec2                m        = v.mouse;
    const int                   cx = st.scripted ? st.target_x : g.cellX( m.x ), cy = st.scripted ? st.target_y : g.cellY( m.y );

    if ( st.drag == ZoneToolState::Drag::None && v.hovered && v.in_image && ImGui::IsMouseClicked( ImGuiMouseButton_Left ) ) {
        st.press = m;
        int edges = 0;
        if ( st.selected >= 0 && list[(std::size_t)st.selected].level == st.level && editable( list[(std::size_t)st.selected], g ) )
            edges = edgeHit( g, list[(std::size_t)st.selected], m );
        if ( edges ) {
            st.drag    = ZoneToolState::Drag::Resize;
            st.start   = list[(std::size_t)st.selected];
            st.edges   = edges;
            st.preview = st.start;
        } else {
            int hit = -1;
            for ( int i = 0; i < (int)list.size(); ++i ) {
                const Zones::Zone& z = list[(std::size_t)i];
                if ( z.level == st.level && cx >= z.x0 && cx < z.x1 && cy >= z.y0 && cy < z.y1 ) hit = i;
            }
            if ( hit >= 0 ) {
                selectZone( st, list, hit );
                if ( editable( list[(std::size_t)hit], g ) ) {
                    st.drag    = ZoneToolState::Drag::Move;
                    st.start     = list[(std::size_t)hit];
                    st.grab_x    = cx;
                    st.grab_y    = cy;
                    st.preview   = st.start;
                    st.move_dx   = 0;
                    st.move_dy   = 0;
                    st.move_plan = ZoneMovePlan{ list, {} };
                }
            } else {
                selectZone( st, list, -1 );
                if ( level_ok && region.allows( cx, cy ) ) {
                    st.drag    = ZoneToolState::Drag::Create;
                    st.start   = Zones::Zone{ st.level, cx, cy, cx + 1, cy + 1 };
                    st.preview = st.start;
                }
            }
        }
        zs.dragging = st.drag != ZoneToolState::Drag::None;
    }

    if ( st.drag != ZoneToolState::Drag::None ) {
        switch ( st.drag ) {
            case ZoneToolState::Drag::Create:
                st.preview = region.fit( st.start, std::min( st.start.x0, cx ), std::min( st.start.y0, cy ), std::max( st.start.x0, cx ) + 1,
                                         std::max( st.start.y0, cy ) + 1 );
                break;
            case ZoneToolState::Drag::Move: {
                const int dx = cx - st.grab_x, dy = cy - st.grab_y;
                if ( dx != st.move_dx || dy != st.move_dy ) {
                    st.move_dx   = dx;
                    st.move_dy   = dy;
                    st.move_plan = planZoneMove( list, st.selected, dx, dy, ctx.system().zoneGrid(), ctx.system().zoneRules() );
                }
                st.preview = Zones::Zone{ st.start.level, st.start.x0 + dx, st.start.y0 + dy, st.start.x1 + dx, st.start.y1 + dy };
                break;
            }
            case ZoneToolState::Drag::Resize:
                st.preview = region.fit( st.start, ( st.edges & 1 ) ? g.nearestEdgeX( m.x ) : st.start.x0, ( st.edges & 4 ) ? g.nearestEdgeY( m.y ) : st.start.y0,
                                         ( st.edges & 2 ) ? g.nearestEdgeX( m.x ) : st.start.x1, ( st.edges & 8 ) ? g.nearestEdgeY( m.y ) : st.start.y1 );
                break;
            case ZoneToolState::Drag::None: break;
        }
        ImGui::SetMouseCursor( st.drag == ZoneToolState::Drag::Move ? ImGuiMouseCursor_ResizeAll
                               : st.drag == ZoneToolState::Drag::Resize ? cursorFor( st.edges ) : ImGuiMouseCursor_Arrow );
        if ( !down ) {
            std::vector<Zones::Zone> next = list;
            const bool travelled = std::hypot( m.x - st.press.x, m.y - st.press.y ) >= kDragPx;
            if ( st.drag == ZoneToolState::Drag::Create ) {
                if ( travelled ) {
                    next.push_back( st.preview );
                    if ( ctx.windows.setup.commitZones( ctx, next ) ) selectZone( st, next, (int)next.size() - 1 );
                }
            } else if ( st.drag == ZoneToolState::Drag::Move ) {
                if ( st.selected >= 0 && ( st.move_dx != 0 || st.move_dy != 0 ) && commitMovePlan( ctx, st.move_plan ) )
                    selectZone( st, st.move_plan.zones, findZoneHolding( st.move_plan.zones, st.preview, ctx.system().zoneGrid() ) );
            } else if ( st.selected >= 0 && st.preview != st.start ) {
                next[(std::size_t)st.selected] = st.preview;
                if ( ctx.windows.setup.commitZones( ctx, next ) ) selectZone( st, next, st.selected );
            }
            cancelZoneDrag( ctx, st );
        }
    }

    ImDrawList* dl = v.dl;
    dl->PushClipRect( v.img_cursor, v.img_p1, true );
    if ( level_ok ) {
        const float alpha = st.drag != ZoneToolState::Drag::None ? 0.28f : 0.10f;
        for ( const Zones::Zone& r : region.rectangles() ) {
            ImVec2 a, b;
            g.rect( r, a, b );
            dl->AddRectFilled( a, b, levelColor( st.level, alpha ) );
            if ( st.drag != ZoneToolState::Drag::None ) dl->AddRect( a, b, levelColor( st.level, 0.5f ), 0.f, 0, 1.f );
        }
    }
    if ( st.drag != ZoneToolState::Drag::None ) {
        const bool rejected = st.drag == ZoneToolState::Drag::Move && !st.move_plan.ok();
        const auto outline  = [&]( const Zones::Zone& z, ImU32 col ) {
            ImVec2 a, b;
            g.rect( z, a, b );
            addDashedRect( dl, a, b, Theme::overlayU32( Theme::Overlay::GuideEdge, 0.9f ), 3.f, 7.f, 5.f );
            addDashedRect( dl, a, b, col, 1.5f, 7.f, 5.f );
        };
        if ( st.drag == ZoneToolState::Drag::Move && !rejected ) {
            for ( std::size_t i = 0; i < st.move_plan.zones.size() && i < list.size(); ++i )
                if ( st.move_plan.zones[i] != list[i] ) outline( st.move_plan.zones[i], levelColor( st.move_plan.zones[i].level ) );
        } else {
            outline( st.preview, rejected ? Theme::overlayU32( Theme::Overlay::Positive ) : levelColor( st.level ) );
        }
        ImVec2 a, b;
        g.rect( st.preview, a, b );
        char label[64];
        if ( rejected ) std::snprintf( label, sizeof label, "x%d  cannot move here", 1 << st.preview.level );
        else            std::snprintf( label, sizeof label, "x%d  %d x %d cells", 1 << st.preview.level, st.preview.x1 - st.preview.x0, st.preview.y1 - st.preview.y0 );
        drawLabel( g, a, label, levelColor( st.preview.level ) );
        if ( rejected ) showTooltipf( "%s", st.move_plan.error.c_str() );
    }
    dl->PopClipRect();

    if ( st.drag == ZoneToolState::Drag::None && v.hovered && v.in_image ) {
        int edges = 0;
        if ( st.selected >= 0 && list[(std::size_t)st.selected].level == st.level && editable( list[(std::size_t)st.selected], g ) )
            edges = edgeHit( g, list[(std::size_t)st.selected], m );
        if ( edges ) {
            ImGui::SetMouseCursor( cursorFor( edges ) );
        } else if ( !level_ok ) {
            showTooltipf( "x%d needs an x%d zone first.", 1 << st.level, 1 << ( st.level - 1 ) );
        } else {
            bool on_zone = false;
            for ( const Zones::Zone& z : list )
                if ( z.level == st.level && cx >= z.x0 && cx < z.x1 && cy >= z.y0 && cy < z.y1 ) on_zone = true;
            if ( on_zone ) {
                ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeAll );
                showTooltipf( "Click to select, drag to move.\nDrag the edges to resize, Del deletes." );
            } else if ( !region.allows( cx, cy ) ) {
                showTooltipf( "Outside the allowed region for x%d:\n%s", 1 << st.level,
                              st.level == 1 ? "zones keep away from non-periodic walls." : "zones lie inside the zones of the next coarser level." );
            } else {
                showTooltipf( "Drag to draw an x%d zone.", 1 << st.level );
            }
        }
    }

    if ( ImGui::IsKeyPressed( ImGuiKey_Delete, false ) && !ImGui::GetIO().WantTextInput &&
         ( v.hovered || ImGui::IsWindowFocused( ImGuiFocusedFlags_RootAndChildWindows ) ) )
        deleteSelectedZone( ctx, st );
}

}

#endif
