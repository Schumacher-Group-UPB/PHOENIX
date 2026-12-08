/**
 * @file setup_launch_section.cpp
 * @brief Setup window launch controls: Validate and report, the launch preview and the editable runstring.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <string>
#include "imgui.h"
#include "imspinner.h"

#include "system/system_parameters.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "misc/shortest_real.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Gui::setup_form;

namespace {

/**
 * @brief Draws the validation report: the verdict and the error and note callouts.
 * @param[in] ok [bool] Whether the configuration validated.
 * @param[in] errors [const std::vector<std::string>&] Validation errors.
 * @param[in] warnings [const std::vector<std::string>&] Validation notes.
 */
void drawLaunchReport( bool ok, const std::vector<std::string>& errors, const std::vector<std::string>& warnings ) {
    if ( ok && errors.empty() ) {
        callout( CalloutKind::Success, "Configuration is valid." );
    } else {
        const std::string head = std::to_string( errors.size() ) + ( errors.size() == 1 ? " error" : " errors" ) + " - not launched.";
        callout( CalloutKind::Warning, head.c_str() );
    }
    for ( const auto& e : errors ) callout( CalloutKind::Warning, e.c_str() );
    for ( const auto& w : warnings ) callout( CalloutKind::Info, w.c_str() );
}

}

void SetupWindow::discardRunstringEdits() {
    runstring_dirty_ = false;
    runstring_cache_.clear();
}

void SetupWindow::syncRunstringBuffer( const std::string& text ) {
    const std::size_t cap = std::max<std::size_t>( text.size() + 2048, 8192 );
    runstring_buf_.assign( cap, '\0' );
    std::copy( text.begin(), text.end(), runstring_buf_.begin() );
}

void SetupWindow::refreshLaunchPreview( const GuiContext& ctx ) {
    constexpr double kSettleSeconds = 0.6;
    if ( effective_runstring_ != preview_source_ ) {
        const bool first = preview_source_.empty();
        preview_source_  = effective_runstring_;
        preview_pending_ = true;
        preview_due_     = ImGui::GetTime() + ( first || ctx.capturing ? 0.0 : kSettleSeconds );
    }
    if ( preview_pending_ && ImGui::GetTime() >= preview_due_ ) {
        preview_         = previewLaunch( preview_source_ );
        preview_pending_ = false;
    }
}

std::string SetupWindow::composeStaged( const GuiContext& ctx ) const {
    const SystemParameters& sys           = ctx.system();
    const bool              switch_system = ctx.setup.systemSwitchStaged( sys.system_name );
    return ctx.setup.import_staged ? composeLaunchRunstringFromBase( ctx.setup.import_runstring, ctx.setup.staged )
           : switch_system         ? composeSystemSwitchRunstring( sys, ctx.setup.selected_system, ctx.setup.staged )
                                   : composeLaunchRunstring( sys, ctx.setup.staged );
}

void SetupWindow::refreshRunstring( GuiContext& ctx ) {
    const std::string composed = composeStaged( ctx );

    if ( composed != runstring_cache_ ) {
        runstring_cache_ = composed;
        if ( !runstring_dirty_ ) syncRunstringBuffer( runstring_cache_ );
    }
    effective_runstring_ = runstring_buf_.empty() ? runstring_cache_ : std::string( runstring_buf_.data() );
    refreshLaunchPreview( ctx );
}

void SetupWindow::renderLaunchBar( GuiContext& ctx ) {
    propertyRow( "Validate",
                 { nullptr, RowState::Normal, "Parse and range-check this configuration without starting anything.", nullptr, true },
                 [&]( float ) {
                     if ( buttonSecondary( ( std::string( Icon::kValidate ) + "  Validate" ).c_str() ) ) {
                         LaunchCandidate check = prepareLaunch( effective_runstring_ );
                         setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
                     }
                     return false;
                 } );

    if ( ctx.launch_busy ) {
        ImGui::TextDisabled( "%s", ctx.launch_stage && *ctx.launch_stage ? ctx.launch_stage : "Preparing run..." );
        ImGui::SameLine();
        const ImColor spin_col( Theme::accent() );
        ImSpinner::SpinnerDots( "##launch_spin", &launch_spinner_, 4.f, 2.f, spin_col, 1.6f, 8 );
    }
    if ( have_report_ ) drawLaunchReport( report_ok_, report_errors_, report_warnings_ );
}

void SetupWindow::renderLaunchPreview() {
    if ( !preview_.parsed ) {
        if ( preview_pending_ ) {
            ImGui::TextDisabled( "Checking the runstring..." );
            return;
        }
        for ( const std::string& e : preview_.errors ) {
            callout( CalloutKind::Warning, e.c_str() );
            break;
        }
        return;
    }

    std::string line  = "Launches:";
    int         shown = 0;
    for ( const SlotPreview& slot : preview_.slots ) {
        if ( slot.empty ) continue;
        line += ( shown++ ? ", " : " " ) + slot.name;
    }
    if ( !shown ) line += " no envelopes";
    line += preview_.random ? " | random " + preview_.random_distribution + " " + shortestReal( preview_.random_amplitude )
                            : " | no random state";
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    ImGui::TextWrapped( "%s", line.c_str() );
    ImGui::PopStyleColor();
    if ( ImGui::IsItemHovered() )
        tooltipRich( "Launch preview", "Parsed from the runstring below, which is what Launch runs." );

    std::vector<std::string> notes = preview_.warnings;
    if ( runstring_dirty_ )
        notes.insert( notes.begin(), "The runstring was edited by hand: the settings no longer change what Launch runs." );
    ImGui::Dummy( ImVec2( 0.f, Layout::px( 2.f ) ) );
    for ( const std::string& w : notes ) callout( CalloutKind::Warning, w.c_str() );
}

void SetupWindow::renderRunstring( GuiContext& ctx ) {
    auto& sys = ctx.system();

    if ( runstring_dirty_ )
        callout( CalloutKind::Warning, "Edited: this exact text is what Launch will run." );
    else
        callout( CalloutKind::Info, "Generated from the settings; edit it to override them." );

    ImGui::Dummy( ImVec2( 0.f, Layout::px( 2.f ) ) );
    if ( buttonSecondary( ( std::string( Icon::kDuplicate ) + "  Copy##setup_copy" ).c_str() ) )
        ImGui::SetClipboardText( effective_runstring_.c_str() );
    ImGui::SameLine();
    if ( buttonSecondary( ( std::string( Icon::kSave ) + "  Save...##setup_save" ).c_str() ) )
        ctx.windows.projects.openSaveConfig( effective_runstring_ );
    ImGui::SameLine();
    if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Load...##setup_load" ).c_str() ) ) {
        const std::string picked = pickTextOpenPath( sys.filehandler.workspacePath );
        std::ifstream     in( picked );
        if ( !picked.empty() && in ) {
            const std::string text( ( std::istreambuf_iterator<char>( in ) ), std::istreambuf_iterator<char>() );
            LaunchCandidate   check = prepareLaunch( text );
            if ( check.ok() ) ctx.setup.staged = seedStagedStructural( *check.system );
            setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
            runstring_dirty_ = true;
            syncRunstringBuffer( text );
        }
    }
    if ( ImGui::IsItemHovered() )
        tooltipRich( "Load a config", "Replace the runstring with a saved config file (the equivalent of `--config <file>`). "
                                      "The grid, size, boundary and solver rows are re-read from it; the text itself is what Launch runs." );
    ImGui::SameLine();
    if ( buttonIcon( "##setup_runstring_reset", Icon::kDiscard, "Discard edits: regenerate the runstring from the settings." ) ) {
        runstring_dirty_ = false;
        syncRunstringBuffer( runstring_cache_ );
    }

    ImGui::Dummy( ImVec2( 0.f, Layout::px( 2.f ) ) );
    if ( ImGui::InputTextMultiline( "##setup_runstring", runstring_buf_.data(), runstring_buf_.size(),
                                    ImVec2( -1.f, Layout::px( 200.f ) ) ) )
        runstring_dirty_ = true;
}

}

#endif
