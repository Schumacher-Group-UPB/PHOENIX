/**
 * @file envelope_editor_window.cpp
 * @brief The envelope viewport editor: panel lifecycle and the editor frame around the preview; the component controls live in the Sources tab.
 */

#ifdef SFML_RENDER

#include "analysis/vocabulary.hpp"
#include "gui/envelope/envelope_editor_window.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <string>
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include "system/envelope_runstring.hpp"
#include "implot.h"
#include "solver/solver.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/rail_tabs.hpp"
#include "gui/windows/properties_window.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/envelope/envelope_model.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

bool EnvelopeEditorManager::add( GuiContext& ctx, const std::string& target_label ) {
    const int W = (int)ctx.system().p.N_c;
    const int H = (int)ctx.system().p.N_r;

    if ( ctx.request_mode_build ) {
        ctx.request_mode_build = false;
        const int id = next_id_++;
        EnvelopeEditorPanel p;
        p.panel_id        = id;
        p.open            = true;
        p.saved_dock_id   = ctx.dock.default_dock_id;
        p.preview.init( W, H );
        p.reference_mode  = true;
        p.reference_name  = "mode_reference_" + std::to_string( id );
        p.title           = "Mode Reference###moderef_" + std::to_string( id );
        p.selected_target = ctx.envelopes.firstAvailable();
        p.components.emplace_back();
        p.selected_component = 0;
        p.preview_dirty      = true;
        panels.push_back( std::move( p ) );
        return true;
    }

    const auto hasViewport = [&]( int slot ) {
        return std::any_of( panels.begin(), panels.end(), [&]( const EnvelopeEditorPanel& q ) { return !q.reference_mode && q.selected_target == slot; } );
    };
    int slot = -1;
    for ( int i = 0; i < ctx.envelopes.count() && !target_label.empty(); ++i ) {
        const std::string& label = ctx.envelopes[i].label;
        if ( ctx.envelopes[i].available && label.size() == target_label.size() &&
             std::equal( label.begin(), label.end(), target_label.begin(),
                         []( char a, char b ) { return std::tolower( (unsigned char)a ) == std::tolower( (unsigned char)b ); } ) )
            slot = i;
    }
    for ( int i = 0; i < ctx.envelopes.count() && slot < 0; ++i )
        if ( ctx.envelopes[i].available && !hasViewport( i ) ) slot = i;
    if ( slot < 0 ) slot = ctx.envelopes.firstAvailable();
    if ( !ctx.envelopes.validIndex( slot ) ) return false;

    if ( hasViewport( slot ) ) {
        ImGui::SetWindowFocus( panelForSlot( slot )->title.c_str() );
        return false;
    }
    slotPanel( ctx, slot );
    adoptSlotPanel( slot );
    EnvelopeEditorPanel& p = *panelForSlot( slot );
    p.saved_dock_id        = ctx.dock.default_dock_id;
    if ( !p.preview.valid() ) p.preview.init( W, H );
    p.preview_dirty = true;
    return true;
}

EnvelopeEditorPanel& EnvelopeEditorManager::slotPanel( GuiContext& ctx, int slot ) {
    if ( EnvelopeEditorPanel* existing = panelForSlot( slot ) ) return *existing;
    EnvelopeEditorPanel p;
    p.panel_id        = next_id_++;
    p.open            = false;
    p.selected_target = slot;
    const auto it     = slot_panels.emplace( slot, std::move( p ) ).first;
    syncPanel( ctx, it->second );
    return it->second;
}

void EnvelopeEditorManager::refreshTitles( const GuiContext& ctx ) {
    for ( auto& p : panels ) {
        if ( p.reference_mode ) continue;
        const std::string id = "###enved_" + std::to_string( p.panel_id );
        p.title = ctx.envelopes.validIndex( p.selected_target )
                      ? "Envelope Editor: " + ctx.envelopes[p.selected_target].label + id
                      : "Envelope Editor" + id;
    }
}

void EnvelopeEditorManager::renderPanel( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    syncPanel( ctx, p );
    flushEdit( ctx, p );
    rebuildPreview( ctx, p );

    if ( const ImGuiID target = ctx.dock.targetFor( p.saved_dock_id, p.title.c_str() ) )
        ImGui::SetNextWindowDockID( target, ImGuiCond_Appearing );
    const std::string target_name = ctx.envelopes.validIndex( p.selected_target ) ? ctx.envelopes[p.selected_target].label : std::string( "---" );
    EditorChrome      chrome;
    chrome.data.push_back( [&] {
        ImGui::AlignTextToFramePadding();
        const std::string text = std::string( p.reference_mode ? "Reference for " : "Editing " ) + target_name + ( p.staged ? "  (staged)" : "" );
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
        ImGui::TextUnformatted( text.c_str() );
        ImGui::PopStyleColor();
    } );
    chrome.data.push_back( [&] { previewTabSwitch( p ); } );
    chrome.sidebar = [&] {
        CompactRows compact;
        const bool  spatial = p.active_preview_tab == EnvelopeEditorPanel::PreviewTab::Spatial;
        previewSidebar( ctx, p, spatial, !spatial );
    };
    chrome.actions.push_back( { "env_view", Icon::kEnvelopeView, "", "Open Envelope view: the spatial image and the temporal plot of this envelope together in their own window.", view_open, [this, &p] {
                                    sources_target_id = p.panel_id;
                                    view_open         = true;
                                    ImGui::SetWindowFocus( kEnvelopeViewWindowId );
                                } } );
    chrome.actions.push_back( { "env_toprops", Icon::kSources, "", "Edit components: show this envelope in the Properties Sources tab.", false, [&ctx, &p, this] {
                                    sources_target_id = p.panel_id;
                                    ctx.windows.properties.show( RailTab::Sources );
                                } } );
    if ( p.reference_mode )
        chrome.actions.push_back( { "env_saveref", Icon::kSave, "Save as reference",
                                    "Evaluate this envelope into a standalone matrix, save it to the workspace, and use it as a Mode-analysis reference.",
                                    false, [this, &ctx, &p] {
                                        const std::string path = pickMatrixSavePath( ctx.system().filehandler.workspacePath, p.reference_name + ".npy" );
                                        if ( !path.empty() ) savePanelMatrix( ctx, p, path );
                                    } } );
    setEditorChrome( std::move( chrome ) );
    if ( !beginWindow( ctx, p.title.c_str(), &p.open, 0, WindowSize::Large ) ) {
        endWindow();
        return;
    }
    if ( const ImGuiID dock_id = ImGui::GetWindowDockID() )
        p.saved_dock_id = dock_id;

    const bool focused = ImGui::IsWindowFocused( ImGuiFocusedFlags_RootAndChildWindows );
    const bool clicked = ImGui::IsWindowHovered( ImGuiHoveredFlags_RootAndChildWindows ) && ImGui::IsMouseClicked( ImGuiMouseButton_Left );
    if ( ( focused && !p.was_focused ) || clicked ) sources_target_id = p.panel_id;
    p.was_focused = focused;

    renderPreviewColumn( ctx, p );
    if ( p.reference_mode && !p.last_apply_status.empty() ) ImGui::TextDisabled( "%s", p.last_apply_status.c_str() );

    endWindow();
}

void EnvelopeEditorManager::recordApply( GuiContext& ctx, const EnvelopeEditorPanel& p ) {
    if ( !ctx.envelopes.validIndex( p.selected_target ) ) return;
    const auto& desc = ctx.envelopes[p.selected_target];
    if ( desc.source_env && desc.source_env->size() > 0 ) {
        std::string key = desc.label;
        if ( !key.empty() && ( key.back() == '+' || key.back() == '-' ) ) key.pop_back();
        ctx.timeline_recorder.record( EventCategory::Envelope, key, EnvelopeText::clause( *desc.source_env, { key } ), ctx.system().iteration,
                                      ctx.system().p.t );
    }
    for ( const auto& comp : p.components ) {
        if ( !comp.is_noise_layer || !comp.enabled ) continue;
        const std::size_t type = (std::size_t)std::clamp( comp.noise.type_idx, 0, 2 );
        ctx.timeline_recorder.record( EventCategory::ManualEdit, "noise " + desc.label,
                                      std::string( PHOENIX::Analysis::kNoiseTypeNames[type] ) + " " +
                                          std::to_string( comp.noise.amplitude ) + " seed " +
                                          std::to_string( comp.noise.last_used_seed ) + " corr " +
                                          std::to_string( comp.noise.correlation_length ),
                                      ctx.system().iteration, ctx.system().p.t, comp.noise.last_used_seed );
    }
}

void EnvelopeEditorManager::applyRevision( EnvelopeEditorPanel& p, int idx ) {
    if ( idx < 0 || idx >= (int)p.revisions.size() ) return;
    const auto& rev      = p.revisions[idx];
    p.components         = rev.components;
    p.selected_component = p.components.empty() ? -1 : 0;
    p.preview_dirty      = true;
    p.staged             = true;
}

}

#endif
