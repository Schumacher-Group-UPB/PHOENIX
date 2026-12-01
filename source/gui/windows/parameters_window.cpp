/**
 * @file parameters_window.cpp
 * @brief Parameters window: registry-driven editing of runtime parameter values.
 */

#ifdef SFML_RENDER

#include "gui/windows/parameters_window.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <variant>
#include "imgui.h"
#include "compute/device.hpp"
#include "solver/solver.hpp"
#include "solver/solver_factory.hpp"
#include "backend/backend.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/mini_plot.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {
namespace {

/**
 * @brief Frame tint marking a staged (not-yet-applied) parameter value.
 * @return [ImVec4] Warning colour at 35% alpha.
 */
ImVec4 stagedColor() { return Theme::withAlpha( Theme::warning(), 0.35f ); }

/**
 * @brief Whether a key is edited by the History Matrix window instead.
 * @param[in] cli_key [const char*] CLI key of a parameter; may be null.
 * @return [bool] true for the `--history*` matrix-region keys.
 */
bool isHistoryKey( const char* cli_key ) {
    static const char* kKeys[] = {
        "--historyMatrix", "--historyStartTime", "--historyEndTime",
        "--historySubsample", "--historyStartX", "--historyStartY",
        "--historyEndX", "--historyEndY",
    };
    if ( !cli_key ) return false;
    for ( const char* k : kKeys )
        if ( std::strcmp( cli_key, k ) == 0 ) return true;
    return false;
}

/**
 * @brief Whether a key is half of a cadence pair owned by the Control window's picker.
 * @param[in] cli_key [const char*] CLI key of a parameter; may be null.
 * @return [bool] true for the output and FFT cadence value and unit keys and the channel `at` list keys.
 */
bool isCadenceKey( const char* cli_key ) {
    static const char* kKeys[] = {
        "--outputCadence", "--outputCadenceUnit", "--fftCadence", "--fftCadenceUnit", "--fftOnce",
        "--fftEnabled", "--outputCadenceGui", "--outputCadencePoints", "--outputCadenceCuts",
        "--outputCadenceStats", "--outputCadenceHistory", "--outputAtGui", "--outputAtPoints",
        "--outputAtCuts", "--outputAtStats", "--outputAtHistory",
    };
    if ( !cli_key ) return false;
    for ( const char* k : kKeys )
        if ( std::strcmp( cli_key, k ) == 0 ) return true;
    return false;
}

/**
 * @brief Case-insensitive substring test.
 * @param[in] haystack [const char*] Text searched; may be null.
 * @param[in] needle [const std::string&] Lower-case text looked for.
 * @return [bool] true when @p needle occurs in @p haystack, or when @p needle is empty.
 */
bool containsLower( const char* haystack, const std::string& needle ) {
    if ( needle.empty() ) return true;
    if ( !haystack ) return false;
    std::string h( haystack );
    std::transform( h.begin(), h.end(), h.begin(), []( unsigned char c ) { return (char)std::tolower( c ); } );
    return h.find( needle ) != std::string::npos;
}

/**
 * @brief Whether a parameter belongs to the filtered view.
 * @param[in] d [const ParameterDescriptor&] Descriptor to test.
 * @param[in] needle [const std::string&] Lower-case filter text; empty matches everything.
 * @return [bool] true when the name, CLI key or section title contains the filter text.
 */
bool matchesFilter( const ParameterDescriptor& d, const std::string& needle ) {
    return containsLower( d.display_name, needle ) || containsLower( d.cli_key, needle ) ||
           containsLower( categoryTitle( d.category ), needle );
}

/**
 * @brief The row label without a trailing "[unit]" that the unit column already shows.
 * @param[in] d [const ParameterDescriptor&] Descriptor whose display name is shortened.
 * @param[in] unit [const std::string&] Unit shown in the unit column; empty keeps the name unchanged.
 * @return [std::string] The display name, minus a trailing bracketed unit when @p unit is non-empty.
 */
std::string rowLabel( const ParameterDescriptor& d, const std::string& unit ) {
    std::string name = d.display_name ? d.display_name : "";
    const auto  open = name.rfind( " [" );
    if ( !unit.empty() && open != std::string::npos && name.back() == ']' ) name.erase( open );
    return name;
}
}

std::string ParametersWindow::keyOf( const ParameterDescriptor& d ) {
    if ( d.cli_key ) return std::string( d.cli_key );
    return d.display_name ? std::string( d.display_name ) : std::string();
}

void ParametersWindow::captureDefaults( SystemParameters& sys ) {
    saved_defaults_.clear();
    for ( const auto& d : ParameterRegistry::all() )
        if ( d.runtime_updatable && d.get )
            saved_defaults_.emplace( d.display_name, d.get( sys ) );
}

const ParamValue* ParametersWindow::stagedValue( const ParameterDescriptor& d ) const {
    if ( live_apply_ ) return nullptr;
    const auto it = pending_.find( keyOf( d ) );
    return it == pending_.end() ? nullptr : &it->second;
}

void ParametersWindow::renderParamLabel( const ParameterDescriptor& d, const std::string& label, float label_col ) {
    ImGui::TableSetColumnIndex( 0 );
    ImGui::AlignTextToFramePadding();
    const bool truncated = ImGui::CalcTextSize( label.c_str() ).x > label_col;
    if ( !truncated ) {
        ImGui::TextUnformatted( label.c_str() );
    } else {
        std::string s = label;
        const float ell_w = ImGui::CalcTextSize( "\xe2\x80\xa6" ).x;
        while ( !s.empty() && ImGui::CalcTextSize( s.c_str() ).x + ell_w > label_col )
            s.pop_back();
        s += "\xe2\x80\xa6";
        ImGui::TextUnformatted( s.c_str() );
    }
    if ( !ImGui::IsItemHovered() ) return;
    if ( truncated && d.tooltip ) showTooltipf( "%s\n%s", label.c_str(), d.tooltip );
    else if ( truncated )         showTooltipf( "%s", label.c_str() );
    else if ( d.tooltip )         showTooltipf( "%s", d.tooltip );
}

void ParametersWindow::renderEditModeBar( GuiContext& ctx ) {
    ImGui::SetNextItemWidth( -1.f );
    (void)ImGui::InputTextWithHint( "##param_filter", "Filter by name, CLI key or section", filter_,
                                    sizeof( filter_ ) );

    static const SegmentItem kModes[] = {
        { "Staged", Theme::accent(), "Edits are held (tinted) until you press Apply." },
        { "Live", Theme::success(), "Every edit is applied to the solver immediately." },
    };
    int mode = live_apply_ ? 1 : 0;
    if ( segmentedSingle( "##param_mode", kModes, 2, mode ) ) {
        live_apply_ = ( mode == 1 );
        if ( live_apply_ ) applyPending( ctx );
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled( "%s", live_apply_ ? "edits apply immediately" : "edits wait for Apply" );

    if ( pending_.empty() ) return;

    ImGui::AlignTextToFramePadding();
    ImGui::TextColored( Theme::warning(), "%d change%s staged", (int)pending_.size(),
                        pending_.size() == 1 ? "" : "s" );
    ImGui::SameLine();
    if ( accentButton( "Apply##param_apply" ) ) applyPending( ctx );
    attachTooltip( "Apply every staged parameter change at once." );
    ImGui::SameLine();
    if ( ghostButton( "Discard##param_discard" ) ) pending_.clear();
    attachTooltip( "Drop every staged change and keep the applied values." );
}

void ParametersWindow::proposeParameter( GuiContext& ctx, const ParameterDescriptor& d,
                                         const ParamValue& v, bool coalesce ) {
    if ( live_apply_ ) {
        commitParameter( ctx, d, v, coalesce );
        return;
    }
    pending_[keyOf( d )] = v;
}

void ParametersWindow::commitParameter( GuiContext& ctx, const ParameterDescriptor& d,
                                        const ParamValue& v, bool coalesce ) {
    auto&                    sys      = ctx.system();
    const ParamEditContext   edit_ctx = ctx.paramEditContext();

    if ( d.requires_restart && edit_ctx == ParamEditContext::Running ) {
        const std::string name = d.display_name ? d.display_name : keyOf( d );
        pending_restart_list_.push_back( name + " (" + paramValueToString( v ) + ")" );
        return;
    }
    if ( edit_ctx == ParamEditContext::Setup ) {
        if ( d.set ) d.set( sys, v );
        return;
    }

    ScopedSolverPause pause( ctx.solver_ctl );

    if ( d.cli_key && std::strcmp( d.cli_key, "--rngEngine" ) == 0 ) {
        const std::string chosen = std::get<std::string>( v );
        if ( ctx.hasSolver() ) ctx.solver().setRngEngine( chosen );
        else if ( d.set )      d.set( sys, v );
        ctx.solver_ctl.markParametersDirty();
        ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, chosen,
                                      sys.iteration, sys.p.t );
        return;
    }
    const bool noise_was_active = sys.evaluateStochastic();
    if ( d.set ) d.set( sys, v );
    ctx.solver_ctl.markParametersDirtyDebounced();
    if ( d.cli_key && std::strcmp( d.cli_key, "--seed" ) == 0 && ctx.hasSolver() )
        ctx.solver().reseedRandomNumberGenerator( sys.random_seed );
    if ( noise_was_active && !sys.evaluateStochastic() && ctx.hasSolver() )
        ctx.solver().clearRandomNumberBuffer();
    if ( ctx.hasSolver() && ctx.solver().refreshGuardsAndReconcile() ) {
        ctx.matrices.build( ctx.solver() );
        ctx.envelopes.build( ctx.solver() );
    }
    if ( coalesce )
        ctx.timeline_recorder.beginOrContinueGesture( EventCategory::Parameter, d.cli_key,
                                                      paramValueToString( v ), sys.iteration, sys.p.t );
    else
        ctx.timeline_recorder.record( EventCategory::Parameter, d.cli_key, paramValueToString( v ),
                                      sys.iteration, sys.p.t );
}

void ParametersWindow::applyPending( GuiContext& ctx ) {
    if ( pending_.empty() ) return;
    for ( const auto& d : ParameterRegistry::all() ) {
        const auto it = pending_.find( keyOf( d ) );
        if ( it == pending_.end() ) continue;
        if ( d.set ) commitParameter( ctx, d, it->second );
    }
    pending_.clear();
}

namespace {
/**
 * @brief Unit a parameter is expressed in: the active base unit, or the declared one.
 * @param[in] d [const ParameterDescriptor&] Parameter descriptor with an optional dimension index and unit string.
 * @param[in] sys [const SystemParameters&] System parameters supplying the active unit system.
 * @return [std::string] Base unit name for a dimensioned parameter when units are ready, otherwise the declared unit; empty when neither exists.
 */
std::string unitLabelFor( const ParameterDescriptor& d, const SystemParameters& sys ) {
    if ( d.unit_dim >= 0 && sys.unitsReady() )
        return Units::displayUnit( sys.units().baseName( (Units::Dim)d.unit_dim ) );
    if ( d.unit && *d.unit ) return Units::displayUnit( d.unit );
    return {};
}
}

void ParametersWindow::renderUnitEditor( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();
    if ( !sys.unitsReady() || !d.set || !d.get ) return;
    const std::string label = unitLabelFor( d, sys );
    if ( label.empty() ) return;

    const ParamValue live = d.get( sys );
    if ( !std::holds_alternative<Type::real>( live ) ) return;

    const std::string key = keyOf( d );
    const std::string id  = "##unitedit_" + key;

    std::string text;
    const auto  it = unit_text_.find( key );
    if ( it != unit_text_.end() ) text = it->second;
    else text = formatScientific( (double)std::get<Type::real>( live ) );

    char buf[128];
    std::strncpy( buf, text.c_str(), sizeof( buf ) - 1 );
    buf[sizeof( buf ) - 1] = '\0';

    ImGui::PushID( id.c_str() );
    ImGui::SetNextItemWidth( -1.f );
    const std::string hint = "type e.g. 1" + label;
    if ( ImGui::InputTextWithHint( "##unitval", hint.c_str(), buf, sizeof( buf ),
                                   ImGuiInputTextFlags_EnterReturnsTrue ) ) {
        unit_text_[key] = buf;
        try {
            const Type::real v = sys.parseQuantityIn( buf, label, key );
            unit_result_[key] = "= " + formatScientific( (double)v ) + " " + label;
            proposeParameter( ctx, d, ParamValue{ v }, false );
        } catch ( const std::exception& ex ) {
            unit_result_[key] = std::string( "invalid: " ) + ex.what();
        }
    }
    const auto rit = unit_result_.find( key );
    if ( rit != unit_result_.end() ) ImGui::TextDisabled( "%s", rit->second.c_str() );
    else ImGui::TextDisabled( "in %s", label.c_str() );
    ImGui::PopID();
}

void ParametersWindow::renderUnitCell( GuiContext& ctx, const ParameterDescriptor& d, const std::string& unit ) {
    if ( unit.empty() ) return;
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled( "%s", unit.c_str() );
    if ( d.type != ParamType::Real || !d.set || !d.get || !ctx.system().unitsReady() ) return;

    const std::string popup = "##unitpop_" + keyOf( d );
    if ( ImGui::IsItemHovered() )
        showTooltipf( "Click to enter a value with its own unit, e.g. 1 %s", unit.c_str() );
    if ( ImGui::IsItemClicked() ) ImGui::OpenPopup( popup.c_str() );
    ImGui::SetNextWindowSize( ImVec2( Layout::px( 260.f ), 0.f ) );
    if ( ImGui::BeginPopup( popup.c_str() ) ) {
        renderUnitEditor( ctx, d );
        ImGui::EndPopup();
    }
}

std::vector<ParametersWindow::Group> ParametersWindow::collectGroups( GuiContext& ctx ) const {
    auto&                  sys      = ctx.system();
    const ParamEditContext edit_ctx = ctx.paramEditContext();
    std::string            needle( filter_ );
    std::transform( needle.begin(), needle.end(), needle.begin(),
                    []( unsigned char c ) { return (char)std::tolower( c ); } );

    std::vector<Group> groups;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !editableIn( d, edit_ctx ) ) continue;
        if ( d.cpu_only ) continue;
        if ( d.launch_directive ) continue;
        if ( isHistoryKey( d.cli_key ) ) continue;
        if ( isCadenceKey( d.cli_key ) ) continue;
        if ( !sys.use_adaptive_timestep &&
             ( std::strcmp( d.cli_key, "--rkvdt" ) == 0 || std::strcmp( d.cli_key, "--tol" ) == 0 ) )
            continue;
        if ( !matchesFilter( d, needle ) ) continue;

        auto group = std::find_if( groups.begin(), groups.end(), [&]( const Group& g ) { return g.cat == d.category; } );
        if ( group == groups.end() ) group = groups.insert( groups.end(), { d.category, {} } );
        group->rows.push_back( &d );
    }
    return groups;
}

void ParametersWindow::renderValueCell( GuiContext& ctx, const ParameterDescriptor& d, bool& any_invalid ) {
    auto&             sys       = ctx.system();
    const ParamValue* staged    = stagedValue( d );
    const bool        is_staged = staged != nullptr;
    const char*       ck        = d.cli_key ? d.cli_key : "";

    if ( std::strcmp( ck, "--dt-adaptive" ) == 0 ) {
        renderDtScheduleEditor( ctx, d );
        return;
    }

    if ( is_staged ) ImGui::PushStyleColor( ImGuiCol_FrameBg, stagedColor() );

    if ( std::strcmp( ck, "--gpu" ) == 0 ) {
        renderDeviceCombo( ctx, d );
    } else if ( std::strcmp( ck, "--backend" ) == 0 ) {
        renderBackendCombo( ctx, d );
    } else if ( std::strcmp( ck, "--rngEngine" ) == 0 ) {
        renderRngEngineCombo( ctx, d );
    } else if ( std::strcmp( ck, "--noiseType" ) == 0 ) {
        ScopedDisabled lock( !sys.evaluateStochastic() );
        renderNoiseTypeCombo( ctx, d );
    } else {
        const bool noise_active  = sys.evaluateStochastic();
        const bool seed_disabled = std::strcmp( ck, "--seed" ) == 0 && !noise_active && !sys.randomly_initialize_system;
        const bool corr_disabled = std::strcmp( ck, "--noiseCorrLength" ) == 0 &&
                                   ( !noise_active || sys.noise_type != "perlin" );
        const bool imag_disabled = std::strcmp( ck, "--imagTime" ) == 0 && !sys.use_imaginary_time;

        bool                      invalid     = false;
        bool                      item_active = false;
        bool                      item_deact  = false;
        std::optional<ParamValue> newval;
        {
            ScopedDisabled lock( seed_disabled || corr_disabled || imag_disabled );
            newval = editParameterValue( d, sys, invalid, staged, &item_active, &item_deact );
        }
        if ( newval ) proposeParameter( ctx, d, *newval, item_active || item_deact );
        else if ( invalid ) any_invalid = true;
        if ( !item_active ) ctx.timeline_recorder.endGesture( keyOf( d ) );
    }

    if ( is_staged ) ImGui::PopStyleColor();
}

void ParametersWindow::renderGroupTable( GuiContext& ctx, const Group& group, bool& any_invalid ) {
    auto&       sys    = ctx.system();
    const float char_w = ImGui::CalcTextSize( "M" ).x;

    std::vector<std::string> units, labels;
    float                    label_sum = 0.f, unit_w = 0.f;
    for ( const auto* d : group.rows ) {
        units.push_back( d->type == ParamType::Real ? unitLabelFor( *d, sys ) : std::string() );
        labels.push_back( rowLabel( *d, units.back() ) );
        label_sum += ImGui::CalcTextSize( labels.back().c_str() ).x;
        unit_w = std::max( unit_w, ImGui::CalcTextSize( units.back().c_str() ).x );
    }
    const float avg       = group.rows.empty() ? 0.f : label_sum / (float)group.rows.size();
    const float unit_col  = unit_w + char_w;
    const float min_edit  = Layout::fieldMd();
    const float room      = ImGui::GetContentRegionAvail().x - unit_col - ImGui::GetFrameHeight() - min_edit;
    const float label_col = std::clamp( avg + 2.f * char_w, 6.f * char_w, std::max( 6.f * char_w, std::min( 14.f * char_w, room ) ) );

    const ImGuiTableFlags flags = ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoPadOuterX |
                                  ImGuiTableFlags_BordersInnerH;
    if ( !ImGui::BeginTable( ( std::string( "##ptbl_" ) + categoryTitle( group.cat ) ).c_str(), 4, flags ) ) return;
    ImGui::TableSetupColumn( "label", ImGuiTableColumnFlags_WidthFixed, label_col );
    ImGui::TableSetupColumn( "editor", ImGuiTableColumnFlags_WidthStretch );
    ImGui::TableSetupColumn( "unit", ImGuiTableColumnFlags_WidthFixed, unit_col );
    ImGui::TableSetupColumn( "reset", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight() );

    for ( std::size_t i = 0; i < group.rows.size(); ++i ) {
        const ParameterDescriptor& d   = *group.rows[i];
        const std::string          key = keyOf( d );

        ImGui::TableNextRow();
        renderParamLabel( d, labels[i], label_col );
        ImGui::TableSetColumnIndex( 1 );
        renderValueCell( ctx, d, any_invalid );
        ImGui::TableSetColumnIndex( 2 );
        renderUnitCell( ctx, d, units[i] );
        ImGui::TableSetColumnIndex( 3 );
        if ( stagedValue( d ) ) {
            ImGui::PushID( key.c_str() );
            if ( ghostButton( ICON_ROTATE_LEFT "##stagedrevert" ) ) pending_.erase( key );
            attachTooltip( "Revert this staged change to the applied value" );
            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

void ParametersWindow::renderDefaultsBar( GuiContext& ctx, bool any_invalid ) {
    auto& sys = ctx.system();

    sectionCardBegin( "##defaults_card" );
    if ( any_invalid ) ImGui::TextColored( Theme::danger(), "Invalid value \xe2\x80\x94 correct it to apply." );

    if ( ghostButton( "Save as Default" ) ) captureDefaults( sys );
    attachTooltip( "Remember the current values as the baseline for Revert to Default." );
    ImGui::SameLine();
    if ( ghostButton( "Revert to Default" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.runtime_updatable || d.requires_restart || !d.set ) continue;
            const auto it = saved_defaults_.find( d.display_name );
            if ( it != saved_defaults_.end() ) d.set( sys, it->second );
        }
        ctx.solver_ctl.markParametersDirty();
        pending_.clear();
        if ( ctx.hasSolver() && ctx.solver().refreshGuardsAndReconcile() ) {
            ctx.matrices.build( ctx.solver() );
            ctx.envelopes.build( ctx.solver() );
        }
    }
    attachTooltip( "Restore every runtime-editable parameter to the saved baseline." );
    sectionCardEnd();
}

void ParametersWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    beginWindow( ctx, "Parameters###params", &open, 0, WindowSize::Small );

    if ( saved_defaults_.empty() ) captureDefaults( ctx.system() );

    sectionCardBegin( "##edit_card" );
    renderEditModeBar( ctx );
    sectionCardEnd();

    if ( !ctx.capturing ) ImGui::BeginChild( "##params_body", ImVec2( 0, 0 ), ImGuiChildFlags_None );

    const std::vector<Group> groups      = collectGroups( ctx );
    const bool               filtering   = filter_[0] != '\0';
    bool                     any_invalid = false;

    if ( groups.empty() && emptyState( ICON_SLIDERS, "No parameter matches the filter.", "Clear filter" ) )
        filter_[0] = '\0';
    for ( const auto& g : groups ) {
        const std::string title = categoryTitle( g.cat );
        const int         ci    = static_cast<int>( g.cat );

        sectionCardBegin( ( std::string( "##cat_" ) + title ).c_str() );
        const SectionHeaderResult hdr = collapsibleSection( ( std::string( "cat" ) + title ).c_str(), title.c_str(),
                                                            filtering || category_open_[ci] );
        if ( !filtering ) category_open_[ci] = hdr.open;
        if ( hdr.open ) renderGroupTable( ctx, g, any_invalid );
        sectionCardEnd();
    }

    renderDefaultsBar( ctx, any_invalid );

    if ( !ctx.capturing ) ImGui::EndChild();

    renderRestartPopup();

    endWindow();
}

void ParametersWindow::renderBackendCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const std::string cur    = staged ? std::get<std::string>( *staged ) : sys.backend;

    const auto&              backends = BackendRegistry::all();
    std::vector<std::string> labels;
    for ( const auto& b : backends )
        labels.push_back( std::string( b.name ) + " (" + BackendRegistry::precisionString( b ) + ")" );
    std::vector<const char*> items;
    for ( auto& s : labels ) items.push_back( s.c_str() );

    int sel = 0;
    for ( int i = 0; i < (int)backends.size(); ++i )
        if ( backends[i].name == cur ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, items.data(), (int)items.size() ) ) {
        if ( sel >= 0 && backends[sel].name != cur )
            proposeParameter( ctx, d, ParamValue{ std::string( backends[sel].name ) } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        showTooltipf( "%s", d.tooltip );
}

void ParametersWindow::renderRngEngineCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const std::string cur    = staged ? std::get<std::string>( *staged ) : sys.rng_engine;

    const auto& engines = BackendRegistry::rngEnginesFor( sys.backend );
    const int   n       = (int)engines.size();
    int         sel     = 0;
    for ( int i = 0; i < n; ++i )
        if ( cur == engines[i] ) { sel = i; break; }

    ImGui::SetNextItemWidth( -1.f );
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, engines.data(), n ) ) {
        const std::string chosen = engines[sel];
        if ( chosen != cur )
            proposeParameter( ctx, d, ParamValue{ chosen } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        showTooltipf( "%s", d.tooltip );
}

void ParametersWindow::renderNoiseTypeCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const std::string cur    = staged ? std::get<std::string>( *staged ) : sys.noise_type;

    static const char* values[] = { "gauss", "random", "perlin" };
    const int          n        = (int)( sizeof( values ) / sizeof( values[0] ) );
    int                sel      = 0;
    for ( int i = 0; i < n; ++i )
        if ( cur == values[i] ) { sel = i; break; }

    const SegmentItem items[] = { { "Gauss", Theme::accent() },
                                  { "Random", Theme::accent() },
                                  { "Perlin", Theme::accent() } };
    if ( segmentedSingle( "##noise", items, n, sel ) ) {
        const std::string chosen = values[sel];
        if ( chosen != cur )
            proposeParameter( ctx, d, ParamValue{ chosen } );
    }
    if ( d.tooltip && ImGui::IsItemHovered() )
        showTooltipf( "%s", d.tooltip );
}

void ParametersWindow::renderDeviceCombo( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    const ParamValue* staged = stagedValue( d );
    const int         cur    = staged ? std::get<int>( *staged ) : sys.cuda_device;

    const int n = Compute::Device::count( sys.backend );

    ImGui::SetNextItemWidth( -1.f );
    if ( n <= 0 ) {
        ScopedDisabled lock( true );
        ImGui::TextUnformatted( ( "No " + sys.backend + " devices" ).c_str() );
        return;
    }

    std::vector<std::string> labels;
    for ( int i = 0; i < n; ++i )
        labels.push_back( std::to_string( i ) + " - " + Compute::Device::info( sys.backend, i ).name );
    std::vector<const char*> names;
    for ( auto& s : labels ) names.push_back( s.c_str() );

    int sel = ( cur >= 0 && cur < n ) ? cur : 0;
    const std::string id = std::string( "##" ) + ( d.display_name ? d.display_name : "" );
    if ( ImGui::Combo( id.c_str(), &sel, names.data(), (int)names.size() ) ) {
        if ( sel != cur )
            proposeParameter( ctx, d, ParamValue{ sel } );
    }
    if ( sel >= 0 && sel < n && ImGui::IsItemHovered() )
        showTooltipf( "%s", Compute::Device::info( sys.backend, sel ).description.c_str() );
}

void ParametersWindow::renderDtScheduleEditor( GuiContext& ctx, const ParameterDescriptor& d ) {
    auto& sys = ctx.system();

    std::vector<std::pair<Type::real, Type::real>> sched;
    if ( d.get ) {
        const ParamValue cur = d.get( sys );
        if ( const auto* s = std::get_if<std::string>( &cur ) )
            sched = decodeDtSchedule( *s );
    }

    if ( sched.empty() ) {
        ImGui::TextDisabled( "no triggers" );
    } else {
        Type::real dt_lo = sched.front().second, dt_hi = sched.front().second;
        for ( const auto& e : sched ) {
            dt_lo = std::min( dt_lo, e.second );
            dt_hi = std::max( dt_hi, e.second );
        }
        ImGui::TextDisabled( "%zu point%s  \xc2\xb7  \xCE\x94t %.4g .. %.4g ps", sched.size(),
                             sched.size() == 1 ? "" : "s", (double)dt_lo, (double)dt_hi );
    }

    if ( ghostButton( "Edit Schedule...##dtsched_open" ) )
        ctx.windows.dt_schedule.open = true;
    attachTooltip( "Open the \xCE\x94t Schedule window: a timeline of trigger time -> \xCE\x94t,\n"
                           "with draggable handles. Edits apply from the next trigger time\n"
                           ">= the current t (the solver cursor is monotonic)." );

    if ( sched.size() >= 2 ) {
        std::vector<float> ys;
        ys.reserve( sched.size() );
        for ( const auto& e : sched ) ys.push_back( (float)e.second );

        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const float  w  = std::min( ImGui::GetContentRegionAvail().x, 260.f );
        const float  h  = 22.f;
        drawMiniHistPlot( ImGui::GetWindowDrawList(), p0, ImVec2( p0.x + w, p0.y + h ),
                          ys.data(), (int)ys.size(),
                          ImGui::GetColorU32( Theme::withAlpha( Theme::accent(), 0.9f ) ),
                          nullptr );
        ImGui::Dummy( ImVec2( w, h ) );
    }
}

void ParametersWindow::renderRestartPopup() {
    if ( !pending_restart_list_.empty() ) {
        std::string joined;
        for ( size_t i = 0; i < pending_restart_list_.size(); ++i )
            joined += ( i ? ", " : "" ) + pending_restart_list_[i];
        restart_msg_ = joined;
        pending_restart_list_.clear();
        ImGui::OpenPopup( "Requires Restart##params" );
    }
    renderMessageBox( "Requires Restart##params",
                      ( restart_msg_ + " cannot be changed during a running simulation.\n"
                        "Restart PHOENIX with the matching CLI argument to apply it." ).c_str() );
}

}

#endif
