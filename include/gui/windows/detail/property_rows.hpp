#pragma once

#ifdef SFML_RENDER

/**
 * @file property_rows.hpp
 * @brief Row helpers shared by the Properties window and the content classes it hosts.
 *
 * Everything here draws kit property rows (label, value, unit, decorator) and decides their state from the
 * run mode, so a setup-time row, a live row and a launch-only row look and behave the same wherever they sit.
 */

#include <string>

#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/widgets/kit.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

/**
 * @brief State of a row whose value is only read at launch: Normal before a launch, Locked while a run exists.
 * @param[in] ctx [const GuiContext&] GUI context supplying the mode.
 * @return [RowState] Normal or Locked.
 */
inline RowState launchOnlyState( const GuiContext& ctx ) {
    return ctx.mode == AppMode::Running ? RowState::Locked : RowState::Normal;
}

/**
 * @brief Draws a read-only row: label, value text and unit.
 * @param[in] label [const char*] Row label.
 * @param[in] value [const std::string&] Value text.
 * @param[in] unit [const char*] Unit text, or nullptr.
 * @param[in] desc [const char*] Tooltip description, or nullptr.
 */
void valueRow( const char* label, const std::string& value, const char* unit = nullptr, const char* desc = nullptr );

/**
 * @brief Draws the row of one registry parameter and routes its edit through the parameter editor.
 * The label, unit, range, choices and tooltip come from the descriptor. Before a launch the value is written
 * to the staged configuration; while running a runtime-updatable value is committed live (or staged, with
 * the amber dot, in staged mode) and every other value is Locked with "Applies at next launch". Fields whose
 * feature is off (the noise seed, the perlin correlation, the imaginary-time amplitude) are Disabled with the reason.
 * A drag cancelled with Escape goes through ParameterEditor::cancel(), so it leaves no timeline event or staged edit.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters and the editor.
 * @param[in] d [const ParameterDescriptor&] Descriptor to edit.
 * @return [bool] true when the value changed this frame.
 */
bool paramRow( GuiContext& ctx, const ParameterDescriptor& d );

/**
 * @brief Draws the placeholder of a system parameter the active system does not declare: a Disabled row with a dash.
 * @param[in] label [const char*] Row label.
 * @param[in] unit [const std::string&] Unit text as declared (typeset on display).
 * @param[in] why [const char*] Why the row is disabled.
 */
void placeholderRow( const char* label, const std::string& unit, const char* why );

/**
 * @brief Whether a text matches the filter, ignoring case.
 * @param[in] haystack [const char*] Text searched; may be null.
 * @param[in] needle [const std::string&] Lower-case filter text; empty matches everything.
 * @return [bool] true when @p needle occurs in @p haystack or is empty.
 */
bool containsLower( const char* haystack, const std::string& needle );

}

#endif
