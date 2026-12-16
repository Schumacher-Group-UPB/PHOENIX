#pragma once

#ifdef SFML_RENDER

/**
 * @file sidebar_rows.hpp
 * @brief One-line property rows for editor settings sidebars: switch, choice, number and autoscale rows.
 *
 * Thin wrappers over propertyRow() so every editor sidebar spells a setting the same way; the controls
 * are the kit's switchControl(), choice() and numberField().
 */

#include "gui/widgets/kit.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Row with a label and an on/off switch.
 * @param[in] label [const char*] Row label (also the id of the switch).
 * @param[in,out] v [bool&] Switch state.
 * @param[in] desc [const char*] Tooltip description, or nullptr.
 * @return [bool] true when the state changed.
 */
bool switchRow( const char* label, bool& v, const char* desc = nullptr );

/**
 * @brief Row with a label and a choice of one option (segmented up to three options, otherwise a dropdown).
 * @param[in] label [const char*] Row label.
 * @param[in] options [const char* const*] Option texts.
 * @param[in] count [int] Number of options.
 * @param[in,out] index [int&] Selected option.
 * @param[in] desc [const char*] Tooltip description, or nullptr.
 * @return [bool] true when the selection changed.
 */
bool choiceRow( const char* label, const char* const* options, int count, int& index, const char* desc = nullptr );

/**
 * @brief Row with a label, a number field and an optional unit.
 * @param[in] label [const char*] Row label.
 * @param[in,out] v [double&] Value.
 * @param[in] unit [const char*] Unit text, or nullptr.
 * @param[in] opts [const NumberOpts&] Bounds, speed and format.
 * @param[in] desc [const char*] Tooltip description, or nullptr.
 * @return [bool] true when the value changed.
 */
bool numberRow( const char* label, double& v, const char* unit = nullptr, const NumberOpts& opts = {},
                const char* desc = nullptr );

/**
 * @brief Row with a label, a float field and an optional unit; the float counterpart of numberRow().
 * @param[in] label [const char*] Row label.
 * @param[in,out] v [float&] Value.
 * @param[in] unit [const char*] Unit text, or nullptr.
 * @param[in] opts [const NumberOpts&] Bounds, speed and format.
 * @param[in] desc [const char*] Tooltip description, or nullptr.
 * @return [bool] true when the value changed.
 */
bool floatRow( const char* label, float& v, const char* unit = nullptr, const NumberOpts& opts = {},
               const char* desc = nullptr );

/**
 * @brief Row with a label and an integer field.
 * @param[in] label [const char*] Row label.
 * @param[in,out] v [int&] Value.
 * @param[in] min [int] Lower bound; the range is unbounded unless min < max.
 * @param[in] max [int] Upper bound; the range is unbounded unless min < max.
 * @param[in] unit [const char*] Unit text, or nullptr.
 * @param[in] desc [const char*] Tooltip description, or nullptr.
 * @return [bool] true when the value changed.
 */
bool intRow( const char* label, int& v, int min = 0, int max = 0, const char* unit = nullptr,
             const char* desc = nullptr );

/**
 * @brief Row with a label and the Fit / Follow autoscale buttons of one plot axis pair.
 * @param[in] label [const char*] Row label (also the id of the buttons).
 * @param[in,out] f [AxisFollow&] Autoscale state.
 * @return [bool] true when the state changed.
 */
bool autoscaleRow( const char* label, AxisFollow& f );

/**
 * @brief Row with a label and one full-width action button; plain text rows use it for "Clear", "Export" and similar.
 * @param[in] label [const char*] Button text, optionally with a leading icon.
 * @param[in] tooltip [const char*] Hover text, or nullptr.
 * @param[in] danger [bool] Draw as a danger button.
 * @return [bool] true when clicked.
 */
bool actionButton( const char* label, const char* tooltip = nullptr, bool danger = false );

}

#endif
