/**
 * @file workbench.cpp
 * @brief Workbench set: creation, switching and the split of the ini snapshot into editor and sticky parts.
 */

#ifdef SFML_RENDER

#include "gui/core/workbench.hpp"

#include <algorithm>
#include <cstdio>
#include <sstream>

#include "imgui_internal.h"

#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/window_dispatch.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr int kBlankPreset = 3; ///< WorkbenchState::preset of a workbench created empty with one matrix view.

/**
 * @brief The default state of a built-in preset or of the blank workbench.
 * Setup and Run open Time Evolution next to the matrix views, Analysis adds the Spectrum editor.
 * @param[in] preset [int] 0 Setup, 1 Run, 2 Analysis, 3 blank.
 * @param[in] name [const std::string&] Workbench name.
 * @return [WorkbenchState] State with an empty ini (meaning: build the default dock tree) and no panels.
 */
WorkbenchState defaultState( int preset, const std::string& name ) {
    static const std::vector<std::vector<std::string>> kOpen = {
        { "tracked_points" },
        { "tracked_points" },
        { "tracked_points", "tracked_points_fft" },
        {},
    };
    WorkbenchState s;
    s.name   = name;
    s.preset = preset;
    for ( const auto& key : openWindowKeys() )
        s.windows_open[key] = false;
    for ( const auto& key : kOpen[(size_t)std::clamp( preset, 0, 3 )] )
        s.windows_open[key] = true;
    return s;
}

/**
 * @brief The workbench state described by a live workspace.
 * @param[in] live [const LayoutState&] Live workspace.
 * @param[in] name [const std::string&] Name for the state.
 * @param[in] preset [int] Preset index to keep.
 * @return [WorkbenchState] State with the sticky ini sections removed.
 */
WorkbenchState fromLive( const LayoutState& live, const std::string& name, int preset ) {
    WorkbenchState s;
    s.name               = name;
    s.preset             = preset;
    s.imgui_ini_snapshot = WorkbenchSet::stripSticky( live.imgui_ini_snapshot );
    s.panels             = live.panels;
    s.windows_open       = live.windows_open;
    return s;
}

}

WorkbenchSet::WorkbenchSet() {
    items_.push_back( defaultState( 0, "Setup" ) );
    items_.push_back( defaultState( 1, "Run" ) );
    items_.push_back( defaultState( 2, "Analysis" ) );
}

void WorkbenchSet::requestSwitch( int index ) { pending_.push_back( { Op::Switch, index, {} } ); }
void WorkbenchSet::requestAdd( bool copy_current ) { pending_.push_back( { copy_current ? Op::AddCopy : Op::AddEmpty, -1, {} } ); }
void WorkbenchSet::requestDuplicate( int index ) { pending_.push_back( { Op::Duplicate, index, {} } ); }
void WorkbenchSet::requestDelete( int index ) { pending_.push_back( { Op::Delete, index, {} } ); }
void WorkbenchSet::requestReset( int index ) { pending_.push_back( { Op::Reset, index, {} } ); }
void WorkbenchSet::requestMoveEditor( const std::string& window_id, int target ) { pending_.push_back( { Op::MoveEditor, target, window_id } ); }

std::string WorkbenchSet::uniqueName( std::string name, int skip ) const {
    const std::string base = name;
    for ( int n = 2;; ++n ) {
        bool taken = false;
        for ( int i = 0; i < (int)items_.size(); ++i )
            taken = taken || ( i != skip && items_[(size_t)i].name == name );
        if ( !taken ) return name;
        name = base + " " + std::to_string( n );
    }
}

void WorkbenchSet::rename( int index, std::string name ) {
    if ( index < 0 || index >= (int)items_.size() || name.empty() ) return;
    items_[(size_t)index].name = uniqueName( std::move( name ), index );
}

void WorkbenchSet::storeLive( const LayoutState& live ) {
    WorkbenchState& cur = items_[(size_t)active_];
    cur                 = fromLive( live, cur.name, cur.preset );
}

void WorkbenchSet::apply( GuiContext& ctx, int index, const LayoutState& live ) {
    const WorkbenchState wb    = items_[(size_t)index];
    const bool           fresh = wb.imgui_ini_snapshot.empty();
    std::string          sticky;
    (void)stripSticky( live.imgui_ini_snapshot, &sticky );

    LayoutState l = live;
    l.workbenches.clear();
    l.windows_open       = wb.windows_open;
    l.panels             = ( fresh && wb.preset != kBlankPreset ) ? live.panels : wb.panels;
    l.imgui_ini_snapshot = fresh ? std::string() : wb.imgui_ini_snapshot + "\n" + sticky;
    active_              = index;
    (void)applyLayoutState( ctx, l );

    if ( fresh ) {
        ctx.dock.resetToDefault();
        if ( ctx.panels.panels.empty() && ctx.hasSolver() && ctx.matrices.count() > 0 )
            ctx.panels.add( ctx, 0 );
    }
}

void WorkbenchSet::moveEditor( GuiContext& ctx, const Request& r, const LayoutState& live ) {
    const int from = active_;
    if ( r.index == from || r.index >= (int)items_.size() ) return;

    int to = r.index;
    if ( to < 0 ) {
        items_.push_back( defaultState( kBlankPreset, uniqueName( "Workbench", -1 ) ) );
        to = (int)items_.size() - 1;
    }
    WorkbenchState& src = items_[(size_t)from];
    WorkbenchState& dst = items_[(size_t)to];

    const auto& views = ctx.panels.panels;
    const auto  view  = std::find_if( views.begin(), views.end(), [&]( const MatrixPanel& p ) { return p.title == r.window_id; } );
    if ( view != views.end() ) {
        PanelLayoutState state = live.panels[(size_t)( view - views.begin() )];
        src.panels.erase( std::remove_if( src.panels.begin(), src.panels.end(),
                                          [&]( const PanelLayoutState& s ) { return s.panel_id == state.panel_id; } ),
                          src.panels.end() );
        int next_id = state.panel_id;
        for ( const WorkbenchState& wb : items_ )
            for ( const PanelLayoutState& s : wb.panels ) next_id = std::max( next_id, s.panel_id );
        state.panel_id = next_id + 1;
        dst.panels.push_back( std::move( state ) );
    } else {
        const WindowTable table = buildWindowTable( ctx );
        const WindowEntry* e    = findWindow( table, r.window_id );
        for ( const std::string& key : openWindowKeysOf( ctx.windows, e ? e->open : nullptr ) ) {
            src.windows_open[key] = false;
            dst.windows_open[key] = true;
        }
        ctx.dock.dockWhenReady( r.window_id );
    }
    apply( ctx, to, live );
}

void WorkbenchSet::process( GuiContext& ctx ) {
    if ( pending_.empty() ) return;
    const std::vector<Request> requests = std::move( pending_ );
    pending_.clear();

    for ( const Request& r : requests ) {
        const LayoutState live = captureLayout( ctx );
        storeLive( live );
        switch ( r.op ) {
            case Op::Switch:
                if ( r.index >= 0 && r.index < (int)items_.size() && r.index != active_ ) apply( ctx, r.index, live );
                break;
            case Op::AddCopy: {
                WorkbenchState copy = items_[(size_t)active_];
                copy.name           = uniqueName( "Workbench", -1 );
                copy.preset         = -1;
                items_.push_back( std::move( copy ) );
                active_ = (int)items_.size() - 1;
                break;
            }
            case Op::AddEmpty:
                items_.push_back( defaultState( kBlankPreset, uniqueName( "Workbench", -1 ) ) );
                apply( ctx, (int)items_.size() - 1, live );
                break;
            case Op::Duplicate: {
                if ( r.index < 0 || r.index >= (int)items_.size() ) break;
                WorkbenchState copy = items_[(size_t)r.index];
                copy.name           = uniqueName( copy.name + " copy", -1 );
                copy.preset         = -1;
                const int  at         = r.index + 1;
                const bool dup_active = r.index == active_;
                items_.insert( items_.begin() + at, std::move( copy ) );
                if ( dup_active ) active_ = at;
                else apply( ctx, at, live );
                break;
            }
            case Op::Delete: {
                if ( items_.size() <= 1 || r.index < 0 || r.index >= (int)items_.size() ) break;
                const bool was_active = r.index == active_;
                items_.erase( items_.begin() + r.index );
                if ( !was_active ) {
                    if ( r.index < active_ ) --active_;
                } else {
                    const int next = std::min( r.index, (int)items_.size() - 1 );
                    active_        = std::min( active_, (int)items_.size() - 1 );
                    apply( ctx, next, live );
                }
                break;
            }
            case Op::MoveEditor:
                moveEditor( ctx, r, live );
                break;
            case Op::Reset: {
                if ( r.index < 0 || r.index >= (int)items_.size() ) break;
                const WorkbenchState& old = items_[(size_t)r.index];
                items_[(size_t)r.index]   = defaultState( old.preset < 0 ? kBlankPreset : old.preset, old.name );
                if ( r.index == active_ ) apply( ctx, r.index, live );
                break;
            }
        }
    }
}

std::vector<WorkbenchState> WorkbenchSet::snapshot( const LayoutState& live ) const {
    std::vector<WorkbenchState> out = items_;
    out[(size_t)active_]            = fromLive( live, out[(size_t)active_].name, out[(size_t)active_].preset );
    return out;
}

void WorkbenchSet::adopt( std::vector<WorkbenchState> items, int active ) {
    if ( items.empty() ) return;
    items_  = std::move( items );
    active_ = std::clamp( active, 0, (int)items_.size() - 1 );
}

std::string WorkbenchSet::stripSticky( const std::string& ini, std::string* sticky ) {
    char host[32];
    std::snprintf( host, sizeof( host ), "Window=0x%08X", (unsigned)ImHashStr( kPropsHostWindow ) );
    const std::string props_section = std::string( "[Window][" ) + kPropertiesWindowId + "]";

    std::string        out, kept;
    std::istringstream in( ini );
    std::string        line;
    bool               drop_section = false, in_docking = false, drop_tree = false, docking_header_emitted = false;
    while ( std::getline( in, line ) ) {
        if ( !line.empty() && line.back() == '\r' ) line.pop_back();
        if ( !line.empty() && line[0] == '[' ) {
            drop_tree    = false;
            in_docking   = line.rfind( "[Docking]", 0 ) == 0;
            drop_section = line == props_section;
            ( drop_section ? kept : out ) += line + "\n";
            continue;
        }
        if ( drop_section ) {
            kept += line + "\n";
            continue;
        }
        if ( in_docking ) {
            if ( !line.empty() && line[0] != ' ' ) drop_tree = line.find( host ) != std::string::npos;
            if ( drop_tree ) {
                if ( !docking_header_emitted ) {
                    kept += "[Docking][Data]\n";
                    docking_header_emitted = true;
                }
                kept += line + "\n";
                continue;
            }
        }
        out += line + "\n";
    }
    if ( sticky ) *sticky = kept;
    return out;
}

}

#endif
