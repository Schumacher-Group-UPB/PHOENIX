/**
 * @file properties_spec_view.cpp
 * @brief Draws a rail tab from its declarative spec: sections, sub-sections and rows, with the filter and the staged-edit bar.
 */

#ifdef SFML_RENDER

#include "gui/windows/properties_window.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <variant>

#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Whether a section or row offered `when` applies in the current mode.
 * @param[in] when [RowWhen] Declared availability.
 * @param[in] ctx [const GuiContext&] GUI context supplying the mode.
 * @return [bool] true when it is offered now.
 */
bool offered( RowWhen when, const GuiContext& ctx ) {
    if ( when == RowWhen::SetupOnly ) return ctx.mode == AppMode::Setup;
    if ( when == RowWhen::RunningOnly ) return ctx.mode == AppMode::Running;
    return true;
}

/**
 * @brief The system parameters of one group that the spec does not name itself.
 * @param[in] group [SystemParamGroup] Group to list.
 * @return [std::vector<const ParameterDescriptor*>] Descriptors in declaration order.
 */
std::vector<const ParameterDescriptor*> systemRows( SystemParamGroup group ) {
    std::vector<const ParameterDescriptor*> out;
    for ( const ParameterDescriptor& d : ParameterRegistry::all() ) {
        if ( !d.system_scoped || !d.get || !d.set || specNamesKey( d.cli_key ) ) continue;
        if ( systemParamGroup( d.unit ? d.unit : "" ) == group ) out.push_back( &d );
    }
    return out;
}

/**
 * @brief Whether a registry descriptor matches the filter by name, key or section.
 * @param[in] d [const ParameterDescriptor&] Descriptor.
 * @param[in] needle [const std::string&] Lower-case filter text.
 * @param[in] section [const char*] Section title the row sits in.
 * @return [bool] true when any of them contains the text.
 */
bool descriptorMatches( const ParameterDescriptor& d, const std::string& needle, const char* section ) {
    return containsLower( d.display_name, needle ) || containsLower( d.cli_key, needle ) || containsLower( section, needle );
}

/**
 * @brief Whether a row is drawn now: offered in this mode, applicable, and matching the filter.
 * @param[in] ctx [GuiContext&] GUI context.
 * @param[in] row [const SpecRow&] Row to test.
 * @param[in] section [const SpecSection&] Section the row sits in.
 * @param[in] needle [const std::string&] Lower-case filter text; empty matches every row.
 * @return [bool] true when the row is drawn.
 */
bool rowShown( GuiContext& ctx, const SpecRow& row, const SpecSection& section, const std::string& needle ) {
    if ( !offered( row.when, ctx ) ) return false;
    if ( row.key ) {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( row.key );
        if ( !d && row.optional ) return false;
        if ( !d ) return containsLower( row.label, needle ) || containsLower( row.key, needle ) || containsLower( section.title, needle );
        if ( ( std::strcmp( row.key, "--rkvdt" ) == 0 || std::strcmp( row.key, "--tol" ) == 0 ) && !ctx.system().use_adaptive_timestep )
            return false;
        return descriptorMatches( *d, needle, section.title );
    }
    if ( row.custom == CustomRow::Results && ctx.panels.retainedResultBytes() == 0 ) return false;
    if ( row.custom == CustomRow::ZoneSubsteps && ctx.windows.setup.stagedZoneSubsteps( ctx ) == 0 ) return false;
    if ( row.custom == CustomRow::SystemParams ) {
        const auto rows = systemRows( static_cast<SystemParamGroup>( row.arg ) );
        if ( rows.empty() ) return false;
        if ( needle.empty() ) return true;
        for ( const ParameterDescriptor* d : rows )
            if ( descriptorMatches( *d, needle, section.title ) ) return true;
        return false;
    }
    if ( needle.empty() ) return true;
    if ( containsLower( row.label, needle ) || containsLower( section.title, needle ) ) return true;
    for ( const char* k : row.covers )
        if ( containsLower( k, needle ) ) return true;
    return false;
}

/**
 * @brief The Δt schedule row: a summary of the triggers and the button that opens the schedule editor.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters and the schedule window.
 */
void dtScheduleRow( GuiContext& ctx ) {
    const ParameterDescriptor* d = ParameterRegistry::findParameter( "--dt-adaptive" );
    if ( !d || !d->get ) return;
    std::vector<std::pair<Type::real, Type::real>> sched;
    const ParamValue cur = d->get( ctx.system() );
    if ( const auto* s = std::get_if<std::string>( &cur ) ) sched = decodeDtSchedule( *s );

    std::string text = "no triggers";
    if ( !sched.empty() ) {
        Type::real lo = sched.front().second, hi = sched.front().second;
        for ( const auto& e : sched ) {
            lo = std::min( lo, e.second );
            hi = std::max( hi, e.second );
        }
        char buf[96];
        std::snprintf( buf, sizeof( buf ), "%zu point%s, %.4g to %.4g", sched.size(), sched.size() == 1 ? "" : "s", (double)lo, (double)hi );
        text = buf;
    }
    RowOpts o;
    o.unit = Unit::kPs;
    o.desc = d->tooltip;
    o.span = true;
    propertyRow( "\xCE\x94t schedule", o, [&]( float w ) {
        const float bw = Layout::fieldH();
        const float x0 = ImGui::GetCursorPosX();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted( text.c_str() );
        ImGui::SameLine( x0 + std::max( ImGui::CalcTextSize( text.c_str() ).x + ImGui::GetStyle().ItemSpacing.x, w - bw ) );
        if ( buttonIcon( "##dtsched_open", Icon::kDtSchedule, "Open the \xCE\x94t schedule editor." ) ) ctx.windows.dt_schedule.open = true;
        return false;
    } );
}

}

void PropertiesWindow::renderRow( GuiContext& ctx, const SpecRow& row, const SpecSection& section, const std::string& needle ) {
    if ( row.key ) {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( row.key );
        if ( d ) paramRow( ctx, *d );
        else     placeholderRow( row.label ? row.label : row.key, row.unit ? row.unit : "", section.needs_hint );
        return;
    }
    switch ( row.custom ) {
        case CustomRow::SystemParams:
            for ( const ParameterDescriptor* d : systemRows( static_cast<SystemParamGroup>( row.arg ) ) )
                if ( descriptorMatches( *d, needle, section.title ) ) paramRow( ctx, *d );
            break;
        case CustomRow::DtSchedule:    dtScheduleRow( ctx ); break;
        case CustomRow::ParamMode:
        case CustomRow::StateProgress:
        case CustomRow::Speed:
        case CustomRow::Statistics:
        case CustomRow::SaveMatrices:
        case CustomRow::ChannelTable:
        case CustomRow::FftFilter:
        case CustomRow::Results:       ctx.windows.control.renderCustom( ctx, row.custom ); break;
        default:                       ctx.windows.setup.renderCustom( ctx, row.custom, row.arg ); break;
    }
}

void PropertiesWindow::renderSpecTab( GuiContext& ctx, const SpecTab& tab ) {
    std::string needle( filter_ );
    std::transform( needle.begin(), needle.end(), needle.begin(), []( unsigned char c ) { return (char)std::tolower( c ); } );

    for ( const SpecSection& section : tab.sections ) {
        if ( !offered( section.when, ctx ) ) continue;
        int shown = 0;
        std::vector<std::vector<const SpecRow*>> visible( section.subs.size() );
        for ( std::size_t i = 0; i < section.subs.size(); ++i )
            for ( const SpecRow& row : section.subs[i].rows )
                if ( rowShown( ctx, row, section, needle ) ) {
                    visible[i].push_back( &row );
                    ++shown;
                }
        if ( shown == 0 ) continue;

        const bool greyed = section.requires_system && ctx.system().system_name != section.requires_system;
        SectionOpts opts;
        opts.default_open = section.default_open;
        opts.greyed       = greyed;
        opts.tooltip      = greyed ? section.needs_hint : nullptr;
        if ( !needle.empty() ) ImGui::GetStateStorage()->SetInt( ImGui::GetID( section.id ), 1 );

        if ( sectionBegin( section.id, section.icon, section.title, opts ) ) {
            if ( greyed && section.needs_hint ) callout( CalloutKind::Info, section.needs_hint );
            for ( std::size_t i = 0; i < section.subs.size(); ++i ) {
                if ( visible[i].empty() ) continue;
                const SpecSub& sub  = section.subs[i];
                const bool     open = sub.title ? subSectionBegin( sub.id, sub.icon, sub.title ) : true;
                if ( open )
                    for ( const SpecRow* row : visible[i] ) renderRow( ctx, *row, section, needle );
                if ( sub.title && open ) subSectionEnd();
            }
        }
        sectionEnd();
    }
}

bool PropertiesWindow::tabMatches( GuiContext& ctx, RailTab t ) const {
    std::string needle( filter_ );
    std::transform( needle.begin(), needle.end(), needle.begin(), []( unsigned char c ) { return (char)std::tolower( c ); } );
    const SpecTab* spec = propertySpecFor( t );
    if ( !spec ) return containsLower( railTabInfo( t ).label, needle );
    for ( const SpecSection& s : spec->sections ) {
        if ( !offered( s.when, ctx ) ) continue;
        for ( const SpecSub& sub : s.subs )
            for ( const SpecRow& row : sub.rows )
                if ( rowShown( ctx, row, s, needle ) ) return true;
    }
    return false;
}

void PropertiesWindow::renderStagedBar( GuiContext& ctx ) {
    auto& editor = ctx.windows.parameters;
    if ( ctx.mode != AppMode::Running || editor.stagedCount() == 0 ) return;

    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::withAlpha( Theme::warning(), 0.10f ) );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::withAlpha( Theme::warning(), 0.55f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, Layout::px( Layout::kRadius ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.f );
    ImGui::BeginChild( "##staged_bar", ImVec2( 0.f, Layout::px( 56.f ) ), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar );
    {
        const float bw = Layout::px( 72.f ), bd = Layout::px( 78.f ), gap = ImGui::GetStyle().ItemSpacing.x;
        const float avail = ImGui::GetContentRegionAvail().x;
        ImGui::BeginGroup();
        ImGui::TextColored( Theme::warning(), "%d staged edit%s", editor.stagedCount(), editor.stagedCount() == 1 ? "" : "s" );
        {
            ScopedUiFont f( UiFont::Small );
            ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
            ImGui::TextUnformatted( "applies to the running simulation" );
            ImGui::PopStyleColor();
        }
        ImGui::EndGroup();
        ImGui::SameLine( ImGui::GetCursorPosX() + std::max( 0.f, avail - bw - bd - gap - ImGui::GetItemRectSize().x ) );
        if ( buttonPrimary( "Apply", ImVec2( bw, 0.f ) ) ) editor.applyStaged( ctx );
        ImGui::SameLine();
        if ( buttonSecondary( "Discard", ImVec2( bd, 0.f ) ) ) editor.discardStaged();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar( 2 );
    ImGui::PopStyleColor( 2 );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
}

}

#endif
