/**
 * @file setup_launch_section.cpp
 * @brief Setup window launch controls: the sticky Launch/Validate bar and the editable runstring.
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
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Gui::setup_form;

namespace {

/**
 * @brief One-line summary of the configuration a launch would start.
 * @param[in] ctx [GuiContext&] Context supplying the staged grid, the system and the backend.
 * @return [std::string] "system | NxM | backend precision", with the staged system when it differs from the active one.
 */
std::string configSummary( GuiContext& ctx ) {
    const auto&       sys    = ctx.system();
    const std::string system = ctx.setup.selected_system.empty() ? sys.system_name : ctx.setup.selected_system;
    std::string       grid   = ctx.setup.staged["--N"];
    std::replace( grid.begin(), grid.end(), ' ', 'x' );
    return system + "  |  " + grid + "  |  " + sys.backend + " " + DSL::precisionCeilingName( sys.precision );
}

/**
 * @brief Draws the validation report: the verdict line and the error and note lists.
 * The lists sit in a bounded scrolling child so a long report cannot push the sections out of view.
 * @param[in] ok [bool] Whether the configuration validated.
 * @param[in] errors [const std::vector<std::string>&] Validation errors.
 * @param[in] warnings [const std::vector<std::string>&] Validation notes.
 */
void drawLaunchReport( bool ok, const std::vector<std::string>& errors, const std::vector<std::string>& warnings ) {
    if ( ok && errors.empty() )
        ImGui::TextColored( Theme::success(), ICON_CHECK "  Configuration is valid." );
    else
        ImGui::TextColored( Theme::danger(), ICON_TRIANGLE_EXCLAMATION "  %d error%s - not launched.",
                            (int)errors.size(), errors.size() == 1 ? "" : "s" );
    if ( errors.empty() && warnings.empty() ) return;

    const int   lines  = (int)( errors.size() + warnings.size() );
    const float height = std::min( lines, 4 ) * ImGui::GetTextLineHeightWithSpacing() +
                         2.f * ImGui::GetStyle().WindowPadding.y;
    ImGui::BeginChild( "##setup_report", ImVec2( 0.f, height ), ImGuiChildFlags_Borders );
    for ( const auto& e : errors ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::danger() );
        ImGui::TextWrapped( "%s", e.c_str() );
        ImGui::PopStyleColor();
    }
    for ( const auto& w : warnings ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::warning() );
        ImGui::TextWrapped( "%s", w.c_str() );
        ImGui::PopStyleColor();
    }
    ImGui::EndChild();
}

}

void SetupWindow::syncRunstringBuffer( const std::string& text ) {
    const std::size_t cap = std::max<std::size_t>( text.size() + 2048, 8192 );
    runstring_buf_.assign( cap, '\0' );
    std::copy( text.begin(), text.end(), runstring_buf_.begin() );
}

void SetupWindow::refreshRunstring( GuiContext& ctx ) {
    auto&      sys           = ctx.system();
    const bool switch_system = !ctx.setup.import_staged && !ctx.setup.selected_system.empty()
                               && ctx.setup.selected_system != sys.system_name;
    const std::string composed =
        ctx.setup.import_staged ? composeLaunchRunstringFromBase( ctx.setup.import_runstring, ctx.setup.staged )
        : switch_system ? composeSystemSwitchRunstring( sys, ctx.setup.selected_system, ctx.setup.staged )
                        : composeLaunchRunstring( sys, ctx.setup.staged );

    if ( composed != runstring_cache_ ) {
        runstring_cache_ = composed;
        if ( !runstring_dirty_ ) syncRunstringBuffer( runstring_cache_ );
    }
    effective_runstring_ = runstring_buf_.empty() ? runstring_cache_ : std::string( runstring_buf_.data() );
}

void SetupWindow::renderLaunchBar( GuiContext& ctx ) {
    {
        ScopedDisabled lock( ctx.launch_busy );
        if ( accentButton( ctx.launch_busy ? "Launching..." : ICON_PLAY "  Launch", Layout::buttonLg() ) ) {
            ctx.pending_launch = effective_runstring_;
            have_report_       = false;
        }
    }
    attachTooltip( "Validate, build a fresh session from this runstring and start it." );

    ImGui::SameLine();
    if ( ghostButton( "Validate", Layout::buttonMd() ) ) {
        LaunchCandidate check = prepareLaunch( effective_runstring_ );
        setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
    }
    attachTooltip( "Parse and range-check this configuration without starting anything." );

    ImGui::SameLine();
    (void)toggleChip( ICON_PAUSE "  Start paused##setup_startpaused", ctx.setup.start_paused, Theme::accent() );
    attachTooltip( "Create the solver and stop before the first step, so pumps, envelopes and\n"
                   "views can be set up against a real grid before time advances." );

    if ( ctx.launch_busy ) {
        ImGui::TextDisabled( "%s", ctx.launch_stage && *ctx.launch_stage ? ctx.launch_stage : "Preparing run..." );
        ImGui::SameLine();
        const ImColor spin_col( Theme::accent() );
        ImSpinner::SpinnerDots( "##launch_spin", &launch_spinner_, 4.f, 2.f, spin_col, 1.6f, 8 );
    } else {
        ImGui::TextDisabled( "%s", configSummary( ctx ).c_str() );
    }

    if ( have_report_ ) drawLaunchReport( report_ok_, report_errors_, report_warnings_ );
    ImGui::Separator();
}

void SetupWindow::renderRunstringSection( GuiContext& ctx ) {
    auto& sys = ctx.system();

    if ( runstring_dirty_ )
        ImGui::TextColored( Theme::warning(), "Edited: this exact text is what Launch will run." );
    else
        ImGui::TextDisabled( "Generated from the settings above; edit it to override them." );

    if ( ghostButton( ICON_SLIDERS "  Parameters##setup_params" ) ) ctx.windows.parameters.open = true;
    attachTooltip( "Open the Parameters window to edit physics, time and output." );
    ImGui::SameLine();
    if ( ghostButton( "Copy##setup_copy" ) ) ImGui::SetClipboardText( effective_runstring_.c_str() );
    attachTooltip( "Copy the runstring to the clipboard." );
    ImGui::SameLine();
    if ( ghostButton( "Save...##setup_save" ) ) ctx.windows.projects.openSaveConfig( effective_runstring_ );
    attachTooltip( "Save the runstring as a config file (relaunch with `--config <file>`)." );
    ImGui::SameLine();
    if ( ghostButton( "Load...##setup_load" ) ) {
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
    attachTooltip( "Replace the runstring with a saved config file (the equivalent of `--config <file>`).\n"
                   "The grid, size, boundary and solver rows are re-read from it; the text itself is what Launch runs." );
    ImGui::SameLine();
    if ( ghostButton( ICON_ROTATE_LEFT "##setup_runstring_reset" ) ) {
        runstring_dirty_ = false;
        syncRunstringBuffer( runstring_cache_ );
    }
    attachTooltip( "Discard edits: regenerate the runstring from the settings above." );

    if ( ImGui::InputTextMultiline( "##setup_runstring", runstring_buf_.data(), runstring_buf_.size(),
                                    ImVec2( -1.f, Layout::px( 200.f ) ) ) )
        runstring_dirty_ = true;
}

}

#endif
