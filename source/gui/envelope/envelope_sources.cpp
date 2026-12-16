/**
 * @file envelope_sources.cpp
 * @brief The Sources rail tab: envelope slots, the selected envelope's components, presets and apply controls as kit rows.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include "implot.h"

#include "analysis/vocabulary.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_model.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "system/envelope_expression.hpp"
#include "system/envelope_presets.hpp"
#include "system/envelope_runstring.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Transient state of the Sources tab's Presets section; everything else lives in the edited panel.
 */
struct SourcesState {
    std::string preset_name;          ///< Name field of the Presets section.
    int         preset_sel = -1;      ///< Selected preset index.
    std::string preset_status;        ///< Result line of the last preset action.
    bool        preset_error = false; ///< Whether the last preset action failed.
};

/**
 * @brief The single Sources state.
 * @return [SourcesState&] State shared by the frames of the tab.
 */
SourcesState& state() {
    static SourcesState s;
    return s;
}

/**
 * @brief Draws a float row with an optional unit.
 * @param[in] label [const char*] Row label.
 * @param[in] unit [const char*] Unit text or nullptr.
 * @param[in,out] v [float&] Value.
 * @param[in] desc [const char*] Tooltip description or nullptr.
 * @return [bool] true when the value changed.
 */
bool floatRow( const char* label, const char* unit, float& v, const char* desc = nullptr ) {
    RowOpts o;
    o.unit = unit;
    o.desc = desc;
    return propertyRow( label, o, [&]( float w ) {
        double d = v;
        if ( !numberField( "##v", d, w ) ) return false;
        v = (float)d;
        return true;
    } );
}

/**
 * @brief Draws an integer row.
 * @param[in] label [const char*] Row label.
 * @param[in,out] v [int&] Value.
 * @param[in] lo [int] Lower bound.
 * @param[in] hi [int] Upper bound; equal to @p lo for unbounded.
 * @param[in] desc [const char*] Tooltip description or nullptr.
 * @return [bool] true when the value changed.
 */
bool intRow( const char* label, int& v, int lo, int hi, const char* desc = nullptr ) {
    RowOpts o;
    o.desc = desc;
    return propertyRow( label, o, [&]( float w ) { return intField( "##v", v, w, lo, hi ); } );
}

/**
 * @brief Draws an X/Y pair row with a link toggle.
 * @param[in] label [const char*] Row label.
 * @param[in] unit [const char*] Unit text or nullptr.
 * @param[in,out] a [float&] First value.
 * @param[in,out] b [float&] Second value; mirrored from @p a while linked.
 * @param[in,out] linked [bool&] Link state.
 * @return [bool] true when either value changed.
 */
bool pairRow( const char* label, const char* unit, float& a, float& b, bool& linked ) {
    RowOpts o;
    o.unit = unit;
    return propertyRow( label, o, [&]( float w ) {
        double x = a, y = b;
        if ( !pairField( "##v", x, y, linked, w ) ) return false;
        a = (float)x;
        b = (float)y;
        return true;
    } );
}

/**
 * @brief Draws a switch row.
 * @param[in] label [const char*] Row label.
 * @param[in,out] v [bool&] Switch state.
 * @param[in] desc [const char*] Tooltip description or nullptr.
 * @return [bool] true when the state changed.
 */
bool switchRow( const char* label, bool& v, const char* desc = nullptr ) {
    RowOpts o;
    o.desc = desc;
    return propertyRow( label, o, [&]( float ) { return toggleSwitch( "##v", v ); } );
}

/**
 * @brief Draws a choice row over C strings.
 * @param[in] label [const char*] Row label.
 * @param[in] items [const std::vector<const char*>&] Option labels.
 * @param[in,out] idx [int&] Selected option.
 * @param[in] desc [const char*] Tooltip description or nullptr.
 * @return [bool] true when the selection changed.
 */
bool choiceRow( const char* label, const std::vector<const char*>& items, int& idx, const char* desc = nullptr ) {
    RowOpts o;
    o.desc = desc;
    return propertyRow( label, o, [&]( float w ) { return choice( "##v", items.data(), (int)items.size(), idx, w ); } );
}

/**
 * @brief Draws a file path row with a Browse button.
 * @param[in] label [const char*] Row label.
 * @param[in,out] path [std::string&] Path; empty means none.
 * @param[in] matrix_file [bool] Browse for a matrix file instead of a text table.
 * @param[in] dir [const std::string&] Start directory of the dialog.
 * @param[in] desc [const char*] Tooltip description.
 * @return [bool] true when the path changed.
 */
bool pathRow( const char* label, std::string& path, bool matrix_file, const std::string& dir, const char* desc ) {
    RowOpts o;
    o.desc = desc;
    o.span = true;
    return propertyRow( label, o, [&]( float w ) {
        bool        changed = false;
        const float bw      = Layout::fieldH();
        ImGui::SetNextItemWidth( std::max( 1.f, w - bw - ImGui::GetStyle().ItemSpacing.x ) );
        if ( ImGui::InputTextWithHint( "##path", "(none)", &path ) ) changed = true;
        ImGui::SameLine();
        if ( buttonIcon( "##browse", Icon::kOpen, "Browse for a file." ) ) {
            const std::string picked = matrix_file ? pickMatrixOpenPath( dir ) : pickTextOpenPath( dir );
            if ( !picked.empty() ) {
                path    = picked;
                changed = true;
            }
        }
        return changed;
    } );
}

/**
 * @brief Name of the partner polarization slot (`x_plus` <-> `x_minus`).
 * @param[in] name [const std::string&] Slot name.
 * @return [std::string] Partner name, or empty when @p name carries no polarization suffix.
 */
std::string partnerName( const std::string& name ) {
    const auto ends = [&]( const std::string& t ) { return name.size() > t.size() && name.compare( name.size() - t.size(), t.size(), t ) == 0; };
    if ( ends( "_plus" ) ) return name.substr( 0, name.size() - 5 ) + "_minus";
    if ( ends( "_minus" ) ) return name.substr( 0, name.size() - 6 ) + "_plus";
    return {};
}

/**
 * @brief Index of the registry row named @p name, or -1.
 * @param[in] reg [const EnvelopeRegistry&] Registry.
 * @param[in] name [const std::string&] Slot name.
 * @return [int] Row index or -1.
 */
int findSlot( const EnvelopeRegistry& reg, const std::string& name ) {
    for ( int i = 0; i < reg.count(); ++i )
        if ( reg[i].label == name ) return i;
    return -1;
}

/**
 * @brief Clause text of a slot's envelope, used to detect changes made elsewhere.
 * @param[in] d [const EnvelopeDescriptor&] Slot.
 * @return [std::string] Clause lines; empty for an empty or missing envelope.
 */
std::string textOf( const EnvelopeDescriptor& d ) {
    return d.source_env && d.source_env->size() > 0 ? EnvelopeText::clause( *d.source_env, { d.label } ) : std::string();
}

/**
 * @brief Short description of an envelope for the slot list.
 * @param[in] d [const EnvelopeDescriptor&] Slot.
 * @return [std::string] "empty" or the term count.
 */
std::string summaryOf( const EnvelopeDescriptor& d ) {
    const int n = d.source_env ? (int)d.source_env->size() : 0;
    if ( n == 0 ) return "empty";
    return std::to_string( n ) + ( n == 1 ? " term" : " terms" );
}

/**
 * @brief Movement parameter label by movement kind.
 * @param[in] kind [int] Movement kind (1..4).
 * @param[in] a [int] Parameter index.
 * @return [const char*] Label.
 */
const char* moveParamLabel( int kind, int a ) {
    static const char* labels[5][3] = { { "", "", "" }, { "vx", "vy", "" }, { "radius", "omega", "" }, { "ax", "ay", "omega" }, { "omega", "", "" } };
    return labels[std::clamp( kind, 0, 4 )][std::clamp( a, 0, 2 )];
}

/**
 * @brief Draws the custom movement path rows and the trajectory plot.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the run length.
 * @param[in,out] p [EnvelopeEditorPanel&] Panel holding the trajectory toggle.
 * @param[in,out] c [SpatialComponentEdit&] Component whose movement is edited.
 * @return [bool] true when anything changed.
 */
bool movementExtras( GuiContext& ctx, EnvelopeEditorPanel& p, SpatialComponentEdit& c ) {
    bool        changed = false;
    const int   npts    = (int)c.move_points.size() / 3;
    const float tmax    = (float)( ctx.system().t_max > 0.0 ? ctx.system().t_max : 1.0 );
    if ( c.move_idx == 5 ) {
        changed |= pathRow( "Path file", c.move_path, false, ctx.system().filehandler.workspacePath,
                            "Read the (t, x, y) points from a text file; inline points are used when empty." );
        int remove_idx = -1;
        for ( int i = 0; i < npts; ++i ) {
            ImGui::PushID( i );
            const std::string lbl = "Point " + std::to_string( i + 1 );
            RowOpts           o;
            o.unit = "t, x, y";
            o.span = true;
            changed |= propertyRow( lbl.c_str(), o, [&]( float w ) {
                bool        any = false;
                const float cw  = std::max( 1.f, ( w - Layout::fieldH() - 3.f * ImGui::GetStyle().ItemSpacing.x ) / 3.f );
                for ( int k = 0; k < 3; ++k ) {
                    double v = c.move_points[(std::size_t)( i * 3 + k )];
                    ImGui::PushID( k );
                    if ( numberField( "##pt", v, cw ) ) {
                        c.move_points[(std::size_t)( i * 3 + k )] = (float)v;
                        any                                       = true;
                    }
                    ImGui::PopID();
                    ImGui::SameLine();
                }
                if ( npts > 1 && buttonIcon( "##ptdel", Icon::kRemove, "Remove this point." ) ) remove_idx = i;
                return any;
            } );
            ImGui::PopID();
        }
        if ( remove_idx >= 0 ) {
            c.move_points.erase( c.move_points.begin() + remove_idx * 3, c.move_points.begin() + remove_idx * 3 + 3 );
            changed = true;
        }
        if ( buttonGhost( "Add point##mvaddpt" ) ) {
            const float lt = npts ? c.move_points[(std::size_t)( ( npts - 1 ) * 3 )] : 0.f;
            c.move_points.push_back( std::min( tmax, lt + 1.f ) );
            c.move_points.push_back( npts ? c.move_points[(std::size_t)( ( npts - 1 ) * 3 + 1 )] : c.x );
            c.move_points.push_back( npts ? c.move_points[(std::size_t)( ( npts - 1 ) * 3 + 2 )] : c.y );
            changed = true;
        }
    }
    if ( c.move_idx != 0 ) {
        switchRow( "Trajectory", p.move_plot_open, "Plot the centre trajectory over the run." );
        if ( p.move_plot_open ) {
            constexpr int      NP = 128;
            const TimeScale    time_scale = timeScaleFor( (double)tmax );
            std::vector<float> ts( NP ), xs( NP ), ys( NP );
            for ( int k = 0; k < NP; ++k ) {
                const Type::real tk = tmax * k / float( NP - 1 );
                Type::real       ox = 0, oy = 0;
                moveOffsetAt( c, tk, ox, oy );
                ts[(std::size_t)k] = (float)( (double)tk * time_scale.factor );
                xs[(std::size_t)k] = (float)( c.x + ox );
                ys[(std::size_t)k] = (float)( c.y + oy );
            }
            if ( ImPlot::BeginPlot( "##mvtplot", ImVec2( -1, Layout::px( 150.f ) ) ) ) {
                ImPlot::SetupAxes( axisLabel( "t", time_scale.unit ).c_str(), axisLabel( "centre", Unit::Kind::Length ).c_str() );
                ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, (double)tmax * time_scale.factor, ImGuiCond_Always );
                ImPlotSpec sx;
                sx.LineColor = Theme::seriesColor( 0 );
                ImPlot::PlotLine( "x(t)", ts.data(), xs.data(), NP, sx );
                ImPlotSpec sy;
                sy.LineColor = Theme::seriesColor( 1 );
                ImPlot::PlotLine( "y(t)", ts.data(), ys.data(), NP, sy );
                ImPlot::EndPlot();
            }
            if ( c.move_idx != 5 && buttonGhost( "Convert to custom path##mvconv" ) ) {
                c.move_points.clear();
                for ( int k = 0; k < 6; ++k ) {
                    const Type::real tk = tmax * k / 5.f;
                    Type::real       ox = 0, oy = 0;
                    moveOffsetAt( c, tk, ox, oy );
                    c.move_points.push_back( (float)tk );
                    c.move_points.push_back( (float)ox );
                    c.move_points.push_back( (float)oy );
                }
                c.move_idx = 5;
                c.move_path.clear();
                changed = true;
            }
        }
    }
    return changed;
}

/**
 * @brief Draws the temporal terms of a spatial component: a counter row with the add button, then one block per term.
 * The terms of a component sum. A term block carries a header row with its remove button only when
 * there is more than one term, so a single term reads as the component's own time dependence.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the workspace.
 * @param[in,out] c [SpatialComponentEdit&] Component edited.
 * @return [bool] true when anything changed.
 */
bool temporalRows( GuiContext& ctx, SpatialComponentEdit& c ) {
    bool changed    = false;
    int  remove_idx = -1;
    bool add        = false;

    RowOpts count_opts;
    count_opts.desc = "A component's temporal terms add up. Each term is one time profile (constant, gauss, iexp, oscillating or loaded from a file).";
    count_opts.span = true;
    propertyRow( "Terms", count_opts, [&]( float ) {
        ImGui::AlignTextToFramePadding();
        ImGui::Text( "%d", (int)c.temporals.size() );
        ImGui::SameLine();
        add = buttonIcon( "##tadd", Icon::kAdd, "Add a temporal term." );
        return false;
    } );

    for ( int ti = 0; ti < (int)c.temporals.size(); ++ti ) {
        auto& t = c.temporals[(std::size_t)ti];
        ImGui::PushID( ti );
        if ( c.temporals.size() > 1 ) {
            const std::string head = "Term " + std::to_string( ti + 1 );
            RowOpts           ho;
            ho.span = true;
            propertyRow( head.c_str(), ho, [&]( float ) {
                if ( buttonIcon( "##tdel", Icon::kRemove, "Remove this temporal term." ) ) remove_idx = ti;
                return false;
            } );
        }
        changed |= choiceRow( "Type", temporalNames(), t.type_idx );
        changed |= pathRow( "Load file", t.load_path, false, ctx.system().filehandler.workspacePath,
                            "Read the drive from a `t real imag` table (`time load <file>`); it replaces the generated profile." );
        changed |= floatRow( "t0", Unit::kPs, t.t0 );
        changed |= floatRow( "sigma", Unit::kPs, t.sigma );
        changed |= floatRow( "freq", Unit::kPerPs, t.freq );
        ImGui::PopID();
    }
    if ( remove_idx >= 0 ) {
        c.temporals.erase( c.temporals.begin() + remove_idx );
        changed = true;
    }
    if ( add ) {
        c.temporals.push_back( TemporalComponentEdit{} );
        changed = true;
    }
    return changed;
}

}


void EnvelopeEditorManager::syncPanel( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    if ( p.reference_mode || !ctx.envelopes.validIndex( p.selected_target ) ) return;
    const EnvelopeDescriptor& d    = ctx.envelopes[p.selected_target];
    const std::string         text = textOf( d );
    if ( p.loaded && ( p.staged || text == p.synced_text ) ) return;
    if ( !p.loaded ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        loadMatrixSnapshot( p, d );
    }
    p.components.clear();
    populatePanelFromEnvelope( p, d );
    p.selected_component = p.components.empty() ? -1 : std::clamp( p.selected_component, 0, (int)p.components.size() - 1 );
    p.synced_text        = text;
    p.staged             = false;
    p.loaded             = true;
    p.preview_dirty      = true;
}

void EnvelopeEditorManager::commitPanel( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision, bool record ) {
    auto& reg = ctx.envelopes;
    if ( p.reference_mode || !reg.validIndex( p.selected_target ) ) return;
    const int  target = p.selected_target;
    const auto apply  = [&]( int idx, bool rev ) {
        p.selected_target = idx;
        const auto& d     = reg[idx];
        if ( ctx.hasSolver() && ( d.host_target || d.real_target || d.cmplx_target ) ) {
            applyToMatrix( ctx, p, rev );
            if ( record ) recordApply( ctx, p );
        } else {
            stageToSource( ctx, p, rev );
        }
    };
    apply( target, push_revision );
    if ( sources_link_tetm ) {
        const int partner = findSlot( reg, partnerName( reg[target].label ) );
        if ( partner >= 0 && reg[partner].available ) apply( partner, false );
    }
    p.selected_target = target;
    p.synced_text     = textOf( reg[target] );
    p.staged          = false;
}

void EnvelopeEditorManager::flushEdit( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    if ( !p.pending_edit ) return;
    p.pending_edit = false;
    if ( p.reference_mode ) return;
    p.staged = true;
    if ( p.live_apply ) commitPanel( ctx, p, false, false );
}

EnvelopeEditorPanel* EnvelopeEditorManager::sourcesPanel( GuiContext& ctx ) {
    auto& reg = ctx.envelopes;
    if ( EnvelopeEditorPanel* p = findPanel( sources_target_id ) ) {
        if ( p->reference_mode || ( reg.validIndex( p->selected_target ) && reg[p->selected_target].available ) ) return p;
    }
    int slot = -1;
    for ( int i = 0; i < reg.count() && slot < 0; ++i )
        if ( reg[i].available && reg[i].source_env && reg[i].source_env->size() > 0 ) slot = i;
    if ( slot < 0 ) slot = reg.firstAvailable();
    if ( !reg.validIndex( slot ) ) return nullptr;
    EnvelopeEditorPanel& p = slotPanel( ctx, slot );
    sources_target_id      = p.panel_id;
    return &p;
}

void EnvelopeEditorManager::renderSources( GuiContext& ctx ) {
    auto& reg = ctx.envelopes;
    auto& st  = state();

    if ( reg.count() == 0 ) {
        callout( CalloutKind::Info, "This system declares no envelope slots." );
        return;
    }
    EnvelopeEditorPanel* target = sourcesPanel( ctx );
    if ( !target ) {
        callout( CalloutKind::Info, "No envelope slot is available." );
        return;
    }
    EnvelopeEditorPanel& p = *target;
    syncPanel( ctx, p );

    bool changed = false;

    if ( sectionBegin( "##src_envelopes", Icon::kEnvelope, "Envelopes" ) ) {
        listBegin( "##src_list" );
        for ( int i = 0; i < reg.count(); ++i ) {
            const EnvelopeEditorPanel* sp  = panelForSlot( i );
            const std::string          sub = summaryOf( reg[i] ) + ( sp && sp->staged ? ", staged" : "" );
            ListRow                    row;
            row.icon     = Icon::kEnvelope;
            row.title    = reg[i].label.c_str();
            row.subtitle = sub.c_str();
            row.badge    = reg[i].available ? nullptr : "inactive";
            row.why      = reg[i].available ? nullptr : reg[i].unavail_reason.c_str();
            row.selected = !p.reference_mode && i == p.selected_target;
            if ( listRow( ( "##src_slot" + std::to_string( i ) ).c_str(), row ) && reg[i].available ) sources_target_id = slotPanel( ctx, i ).panel_id;
        }
        for ( const auto& q : panels ) {
            if ( !q.reference_mode ) continue;
            const std::string title = stripImGuiId( q.title );
            const std::string sub   = "reference, grid of " + ( reg.validIndex( q.selected_target ) ? reg[q.selected_target].label : std::string( "---" ) );
            ListRow           row;
            row.icon     = Icon::kMode;
            row.title    = title.c_str();
            row.subtitle = sub.c_str();
            row.badge    = "reference";
            row.selected = q.panel_id == p.panel_id;
            if ( listRow( ( "##src_ref" + std::to_string( q.panel_id ) ).c_str(), row ) ) sources_target_id = q.panel_id;
        }
        listEnd();
        const std::string partner = p.reference_mode ? std::string() : partnerName( reg[p.selected_target].label );
        const int         pidx    = partner.empty() ? -1 : findSlot( reg, partner );
        RowOpts           lo;
        lo.desc  = "Both polarizations share one envelope: every edit is written to the partner slot too (identical slots are written as one joint clause).";
        lo.state = pidx >= 0 ? RowState::Normal : RowState::Disabled;
        lo.why   = "The selected slot has no TE/TM partner.";
        const bool was_linked = sources_link_tetm;
        if ( propertyRow( "Link TE/TM", lo, [&]( float ) { return toggleSwitch( "##v", sources_link_tetm ); } ) && sources_link_tetm && !was_linked ) changed = true;
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();

    if ( sectionBegin( "##src_selected", Icon::kShape, "Selected envelope" ) ) {
        if ( p.reference_mode ) {
            std::vector<const char*> labels;
            std::vector<int>         slots;
            int                      cur = 0;
            for ( int i = 0; i < reg.count(); ++i ) {
                if ( !reg[i].available ) continue;
                if ( i == p.selected_target ) cur = (int)labels.size();
                labels.push_back( reg[i].label.c_str() );
                slots.push_back( i );
            }
            if ( !labels.empty() && choiceRow( "Edits matrix", labels, cur, "The slot whose grid and polarization the reference preview uses." ) ) {
                p.selected_target = slots[(std::size_t)cur];
                p.preview_dirty   = true;
            }
        } else {
            valueRow( "Edits matrix", reg[p.selected_target].label, nullptr, "The envelope slot this panel writes to." );
        }

        listBegin( "##src_components" );
        for ( int i = 0; i < (int)p.components.size(); ++i ) {
            auto&             c     = p.components[(std::size_t)i];
            const std::string title = "Component " + std::to_string( i + 1 );
            char              sub[96];
            if ( c.is_noise_layer )
                std::snprintf( sub, sizeof sub, "noise %s, amp %.3g", PHOENIX::Analysis::kNoiseTypeNames[(std::size_t)std::clamp( c.noise.type_idx, 0, 2 )], c.noise.amplitude );
            else if ( c.use_expr )
                std::snprintf( sub, sizeof sub, "formula, amp %.3g", c.amp );
            else
                std::snprintf( sub, sizeof sub, "amp %.3g, pos (%.3g, %.3g), size %.3g x %.3g \xC2\xB5m", c.amp, c.x, c.y, c.width_x, c.width_y );
            ListRow row;
            row.icon     = c.is_noise_layer ? Icon::kNoise : Icon::kShape;
            row.title    = title.c_str();
            row.subtitle = sub;
            row.badge    = c.locked ? "locked" : ( c.is_noise_layer ? "noise" : nullptr );
            row.toggle   = &c.enabled;
            row.selected = i == p.selected_component;
            const bool was_enabled = c.enabled;
            if ( listRow( ( "##src_comp" + std::to_string( i ) ).c_str(), row ) ) p.selected_component = i;
            if ( c.enabled != was_enabled ) changed = true;
        }
        listEnd();
        if ( p.components.empty() ) callout( CalloutKind::Info, "No components: the envelope is zero. Use + under the list to add one." );
        const bool        has_comp = p.selected_component >= 0 && p.selected_component < (int)p.components.size();
        const ListActions act      = listButtons( has_comp );
        if ( act.add ) {
            p.components.emplace_back();
            p.components.back().temporals.push_back( TemporalComponentEdit{} );
            p.selected_component = (int)p.components.size() - 1;
            changed              = true;
        }
        if ( act.remove && has_comp ) {
            p.components.erase( p.components.begin() + p.selected_component );
            p.selected_component = std::min( p.selected_component, (int)p.components.size() - 1 );
            changed              = true;
        }
        if ( act.duplicate && has_comp ) {
            const SpatialComponentEdit copy = p.components[(std::size_t)p.selected_component];
            p.components.insert( p.components.begin() + p.selected_component + 1, copy );
            ++p.selected_component;
            changed = true;
        }

        if ( p.selected_component >= 0 && p.selected_component < (int)p.components.size() ) {
            auto&                          c      = p.components[(std::size_t)p.selected_component];
            int                            kind   = c.is_noise_layer ? 2 : ( c.use_expr ? 1 : 0 );
            const int                      before = kind;
            const std::vector<const char*> kinds  = { "Shape", "Formula", "Noise" };
            if ( choiceRow( "Kind", kinds, kind, "Analytic shape, a formula in x and y, or a noise layer applied before the components." ) && kind != before ) {
                c.is_noise_layer = kind == 2;
                c.use_expr       = kind == 1;
                if ( c.use_expr && c.expr.empty() ) c.expr = "exp(-r^2/20)";
                changed = true;
            }
            changed |= switchRow( "Lock", c.locked, "Prevent moving or resizing this component in the viewport." );

            if ( c.is_noise_layer ) {
                if ( !ctx.hasSolver() )
                    callout( CalloutKind::Warning,
                             "Noise layers are applied to the live matrix only. They cannot be written into the launch runstring; "
                             "for a random initial state use Initial state, Random noise (--initRandom)." );
                int                            type = c.noise.type_idx;
                const std::vector<const char*> types( PHOENIX::Analysis::kNoiseTypeNames.begin(), PHOENIX::Analysis::kNoiseTypeNames.end() );
                if ( choiceRow( "Type", types, type ) ) {
                    c.noise.type_idx = type;
                    changed          = true;
                }
                changed |= floatRow( "Amplitude", nullptr, c.noise.amplitude, "Uniform: maximum absolute value; gauss and perlin: standard deviation." );
                if ( c.noise.type_idx == 2 ) changed |= floatRow( "Correlation", Unit::kUm, c.noise.correlation_length, "Spatial correlation length." );
                if ( intRow( "Seed", c.noise.seed, 0, 0, "0 draws a new seed at every rebuild." ) ) {
                    c.noise.seed           = std::max( 0, c.noise.seed );
                    c.noise.last_used_seed = 0;
                    changed                = true;
                }
                if ( c.noise.last_used_seed != 0 ) valueRow( "Used seed", std::to_string( c.noise.last_used_seed ), nullptr, "The seed of the last preview rebuild or apply." );
                RowOpts so;
                so.span = true;
                changed |= propertyRow( "Re-roll", so, [&]( float ) {
                    if ( !buttonGhost( "Re-roll##nr" ) ) return false;
                    c.noise.last_used_seed = 0;
                    return true;
                } );
            } else {
                if ( c.use_expr ) {
                    RowOpts fo;
                    fo.span = true;
                    fo.desc = "Formula in x, y, r and phi (micrometres from the grid centre); constants pi and e.";
                    changed |= propertyRow( "Formula", fo, [&]( float w ) {
                        ImGui::SetNextItemWidth( w );
                        return ImGui::InputTextWithHint( "##expr", "exp(-r^2/20)", &c.expr );
                    } );
                    EnvelopeExpression compiled;
                    std::string        err;
                    if ( EnvelopeExpression::compile( c.expr, compiled, err ) ) valueRow( "Status", "valid", nullptr, "The formula parses and only uses known variables." );
                    else callout( CalloutKind::Warning, err.c_str() );
                    valueRow( "Variables", "x, y, r, phi", Unit::kUm, "Also pi and e; functions exp, sin, cos, sqrt, tanh, abs, step, atan2, arg." );
                }
                changed |= floatRow( "Amplitude", nullptr, c.amp );
                if ( !c.use_expr ) {
                    const bool sub_shape = subSectionBegin( "##src_shape", Icon::kShape, "Shape" );
                    if ( sub_shape ) {
                        changed |= pathRow( "Load file", c.load_path, true, ctx.system().filehandler.workspacePath,
                                            "Read the profile from a matrix file (`load <file>`); shape, width, placement and movement are ignored while set." );
                        changed |= pairRow( "Width", Unit::kUm, c.width_x, c.width_y, c.link_width );
                        changed |= floatRow( "Exponent", nullptr, c.exponent );
                        changed |= choiceRow( "Profile", shapeNames(), c.shape_idx );
                        changed |= switchRow( "Ring", c.flag_ring, "Multiply the profile by r^2." );
                        changed |= switchRow( "Normalize", c.flag_normalize, "Divide the peak by sqrt(2 pi wx wy)." );
                        changed |= switchRow( "Outer exponent", c.flag_outerExp, "Apply the exponent to the whole envelope." );
                        changed |= switchRow( "Local", c.flag_local, "Treat the grid as -1..1 instead of -xmax..xmax." );
                    }
                    if ( sub_shape ) subSectionEnd();
                    const bool sub_place = subSectionBegin( "##src_place", Icon::kPlacement, "Placement" );
                    if ( sub_place ) changed |= pairRow( "Center", Unit::kUm, c.x, c.y, c.link_center );
                    if ( sub_place ) subSectionEnd();
                    const bool sub_move = subSectionBegin( "##src_move", Icon::kMovement, "Movement", false );
                    if ( sub_move ) {
                        changed |= choiceRow( "Move", moveNames(), c.move_idx, "A moving component makes the slot compute on the device." );
                        float* vals[4] = { &c.move_p1, &c.move_p2, &c.move_p3, &c.move_p4 };
                        for ( int a = 0; a < moveArity( c.move_idx ); ++a ) {
                            ImGui::PushID( a );
                            changed |= floatRow( moveParamLabel( c.move_idx, a ), nullptr, *vals[a] );
                            ImGui::PopID();
                        }
                        changed |= movementExtras( ctx, p, c );
                    }
                    if ( sub_move ) subSectionEnd();
                }
                const bool sub_phase = subSectionBegin( "##src_phase", Icon::kEnvelope, "Phase & momentum", false );
                if ( sub_phase ) {
                    changed |= pairRow( "k_0", Unit::kPerUm, c.k0_x, c.k0_y, c.link_k0 );
                    changed |= intRow( "Charge m", c.m, 0, 0, "Topological charge of the phase winding." );
                }
                if ( sub_phase ) subSectionEnd();
            }
            const bool sub_behavior = subSectionBegin( "##src_behavior", Icon::kSettings, "Behaviour", false );
            if ( sub_behavior ) {
                changed |= choiceRow( "Combine", behaviorNames(), c.behavior_idx );
                const std::vector<const char*> ads = { "none", "auto", "value" };
                changed |= choiceRow( "Adaptive \xCE\x94t", ads, c.ads_idx, "none: no effect; auto: sigma/10 over the pulse window; value: a fixed step." );
                if ( c.ads_idx == 2 ) changed |= floatRow( "\xCE\x94t value", Unit::kPs, c.ads_value );
            }
            if ( sub_behavior ) subSectionEnd();
            const bool sub_temporal = subSectionBegin( "##src_temporal", Icon::kTemporal, "Temporal", false );
            if ( sub_temporal ) changed |= temporalRows( ctx, c );
            if ( sub_temporal ) subSectionEnd();
        }
        const bool sub_compute = subSectionBegin( "##src_compute", Icon::kSolver, "Compute", false );
        if ( sub_compute ) {
            changed |= choiceRow( "Mode", computeModeNames(), p.compute_mode_idx,
                                  "auto: cached matrix, or device-inline when a component moves; cached: fill once; device: recompute inside the kernel every step." );
            changed |= intRow( "Cache after", p.cache_after, 0, 1000000, "Steps a moving envelope may stay unchanged before it is cached; 0 disables." );
        }
        if ( sub_compute ) subSectionEnd();
    }
    sectionEnd();

    if ( changed ) p.markEdited();
    flushEdit( ctx, p );

    if ( sectionBegin( "##src_presets", Icon::kPresets, "Presets" ) ) {
        const std::filesystem::path    ws( ctx.system().filehandler.workspacePath );
        const std::vector<std::string> names = EnvelopePresets::list( ws );
        if ( names.empty() ) callout( CalloutKind::Info, "No presets yet. Save the selected envelope to reuse it." );
        else {
            listBegin( "##src_presets_list" );
            for ( int i = 0; i < (int)names.size(); ++i ) {
                ListRow row;
                row.icon     = Icon::kPresets;
                row.title    = names[(std::size_t)i].c_str();
                row.selected = i == st.preset_sel;
                if ( listRow( ( "##preset" + std::to_string( i ) ).c_str(), row ) ) {
                    st.preset_sel  = i;
                    st.preset_name = names[(std::size_t)i];
                }
            }
            listEnd();
        }
        RowOpts no;
        no.span = true;
        propertyRow( "Name", no, [&]( float w ) {
            ImGui::SetNextItemWidth( w );
            ImGui::InputTextWithHint( "##pname", "preset name", &st.preset_name );
            return false;
        } );
        const bool  has_sel = st.preset_sel >= 0 && st.preset_sel < (int)names.size();
        std::string err;
        if ( buttonSecondary( ( std::string( Icon::kSave ) + "  Save" ).c_str() ) ) {
            Envelope tmp     = buildEnvelopeFromPanel( p );
            st.preset_error  = !EnvelopePresets::save( ws, st.preset_name, tmp, { reg[p.selected_target].label }, err );
            st.preset_status = st.preset_error ? err : "Saved preset " + st.preset_name;
        }
        ImGui::SameLine();
        {
            ScopedDisabled off( !has_sel );
            if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Load" ).c_str() ) ) {
                Envelope                 loaded;
                std::vector<std::string> slots;
                if ( EnvelopePresets::load( ws, names[(std::size_t)st.preset_sel], loaded, slots, err ) ) {
                    EnvelopeDescriptor d;
                    d.source_env = &loaded;
                    populatePanelFromEnvelope( p, d );
                    p.selected_component = p.components.empty() ? -1 : 0;
                    p.markEdited();
                    flushEdit( ctx, p );
                    st.preset_error  = false;
                    st.preset_status = "Loaded preset " + names[(std::size_t)st.preset_sel];
                } else {
                    st.preset_error  = true;
                    st.preset_status = err;
                }
            }
            ImGui::SameLine();
            if ( buttonDanger( ( std::string( Icon::kDelete ) + "  Delete" ).c_str() ) ) {
                st.preset_error  = !EnvelopePresets::remove( ws, names[(std::size_t)st.preset_sel], err );
                st.preset_status = st.preset_error ? err : "Deleted preset " + names[(std::size_t)st.preset_sel];
                st.preset_sel    = -1;
            }
        }
        if ( !st.preset_status.empty() ) callout( st.preset_error ? CalloutKind::Warning : CalloutKind::Success, st.preset_status.c_str() );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();

    if ( sectionBegin( "##src_apply", Icon::kApply, "Apply" ) ) {
        if ( p.reference_mode ) {
            callout( CalloutKind::Info, "A reference panel is not written to a slot. Use Save as reference in the editor header." );
        } else {
            int                            mode  = p.live_apply ? 1 : 0;
            const std::vector<const char*> modes = { "Apply", "Live" };
            RowOpts                        mo;
            mo.desc = ctx.hasSolver() ? "Apply writes the edits to the running solver on demand; Live writes every edit at once."
                                      : "Apply stages the edits for the launch on demand; Live stages every edit at once.";
            if ( propertyRow( "Mode", mo, [&]( float w ) { return choice( "##v", modes.data(), 2, mode, w ); } ) ) {
                p.live_apply = mode == 1;
                if ( p.live_apply && !p.live_apply_warned ) ImGui::OpenPopup( "live_apply_warning##lw" );
                else if ( p.live_apply && p.staged ) commitPanel( ctx, p, false, false );
            }
            if ( ImGui::BeginPopupModal( "live_apply_warning##lw", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
                ImGui::TextUnformatted( "Live apply enabled" );
                ImGui::Separator();
                ImGui::PushTextWrapPos( Layout::px( 380.f ) );
                ImGui::TextWrapped( "Every edit is written at once. This bypasses the revision history and cannot be undone. "
                                    "Keep Live off and use Apply for a tracked change." );
                ImGui::PopTextWrapPos();
                ImGui::Separator();
                if ( buttonPrimary( "OK, continue##lw_ok" ) ) {
                    p.live_apply_warned = true;
                    if ( p.staged ) commitPanel( ctx, p, false, false );
                    ImGui::CloseCurrentPopup();
                }
                ImGui::SameLine();
                if ( buttonSecondary( "Cancel##lw_cancel" ) ) {
                    p.live_apply = false;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }
            if ( p.live_apply ) callout( CalloutKind::Warning, "Live: every edit is written at once and bypasses the revision history." );
            {
                ScopedDisabled off( !p.staged );
                if ( buttonPrimary( ( std::string( Icon::kApply ) + "  Apply" ).c_str() ) ) commitPanel( ctx, p, true, true );
            }
            ImGui::SameLine();
            if ( buttonSecondary( ( std::string( Icon::kHistory ) + "  Revisions" ).c_str() ) ) ImGui::OpenPopup( "src_revisions" );
            if ( ImGui::BeginPopup( "src_revisions" ) ) {
                if ( p.revisions.empty() ) ImGui::TextDisabled( "No revisions yet. Each Apply keeps one." );
                for ( int i = 0; i < (int)p.revisions.size(); ++i ) {
                    ImGui::PushID( i );
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted( p.revisions[(std::size_t)i].label.c_str() );
                    ImGui::SameLine();
                    if ( buttonGhost( "Preview##rev", ImVec2( 0, 0 ) ) ) {
                        applyRevision( p, i );
                        ImGui::CloseCurrentPopup();
                    }
                    attachTooltip( "Load this revision into the editor without writing it to the matrix." );
                    ImGui::SameLine();
                    if ( buttonSecondary( "Restore and apply##rev" ) ) {
                        applyRevision( p, i );
                        commitPanel( ctx, p, false, false );
                        ImGui::CloseCurrentPopup();
                    }
                    ImGui::PopID();
                }
                ImGui::EndPopup();
            }
            if ( !p.last_apply_status.empty() ) {
                ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
                ImGui::TextUnformatted( p.last_apply_status.c_str() );
                ImGui::PopStyleColor();
            }
        }
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();
}

}

#endif
