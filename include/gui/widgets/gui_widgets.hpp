#pragma once

#ifdef SFML_RENDER

/**
 * @file gui_widgets.hpp
 * @brief Small shared ImGui building blocks used across all GUI windows.
 *
 * Every function returns true when the bound value changed.
 */

#include <algorithm>
#include <deque>
#include <optional>
#include <string>
#include <vector>
#include "imgui.h"
#include "core/types.hpp"
#include "system/cadence.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Begins a tooltip window with the one tooltip padding (Layout::kTooltipPad on every side).
 * Every tooltip of the GUI goes through this pair, so all of them get the same padding regardless of content.
 * Must be paired with endTooltipFrame().
 */
void beginTooltipFrame();

/**
 * @brief Ends the tooltip started by beginTooltipFrame() and restores the padding.
 */
void endTooltipFrame();

/**
 * @brief Shows a tooltip now, wrapped at 35 em.
 * The single tooltip presentation of the GUI; call it only while the hover condition holds (a raw
 * ImGui::SetTooltip is not allowed because it does not wrap).
 * @param[in] text [const char*] Tooltip text; explicit newlines are kept.
 */
void showTooltip( const char* text );

/**
 * @brief Formatted variant of showTooltip(), for hover regions that are not a single item.
 * @param[in] fmt [const char*] printf-style format string; the remaining arguments are its values.
 */
void showTooltipf( const char* fmt, ... );

/**
 * @brief Shows a formatted, wrapped tooltip when the previous item is hovered.
 * @param[in] fmt [const char*] printf-style format string; the remaining arguments are its values.
 */
void attachTooltip( const char* fmt, ... );

/**
 * @brief Row of radio buttons; entry @p i is disabled when bit @p i of @p disabled_mask is set.
 * @param[in] names [const char* const*] Array of @p count radio labels.
 * @param[in] count [int] Number of radio buttons.
 * @param[in,out] idx [int&] Index of the selected entry; updated on click.
 * @param[in] disabled_mask [unsigned] bit i set → entry i rendered disabled.
 * @return [bool] True when the selection changed.
 */
[[nodiscard]] bool radioRow( const char* const* names, int count, int& idx, unsigned disabled_mask = 0 );

/**
 * @brief Combo over the `comp` names the analysis trackers accept (`cli::kTrackComponents`).
 * @param[in] id [const char*] ImGui id of the combo; may carry a visible label.
 * @param[in,out] comp [std::string&] Selected component name, edited in place.
 * @param[in] count [int] How many of the names to offer, from the first (the mode tracker takes four).
 * @return [bool] true when the selection changed.
 */
bool trackComponentCombo( const char* id, std::string& comp, int count = 5 );

/**
 * @brief Result of cadenceEditor(): the edited cadence (valid when `changed`)
 *        plus whether the user just started interacting (`activated`, used to
 *        auto-arm a channel override).
 */
struct CadenceEdit {
    bool             changed   = false; ///< magnitude or unit changed this frame
    bool             activated = false; ///< the user just started interacting
    PHOENIX::Cadence value;             ///< the edited cadence (valid when changed)
};

/**
 * @brief Drag-or-edit magnitude field of a Cadence: a whole count of at least one for iterations, otherwise a
 * positive time clamped to at least @p dt_ps.
 * @param[in] id [const char*] ImGui id prefix; the field id is `##val<id>`.
 * @param[in,out] c [PHOENIX::Cadence&] Cadence whose `value` is edited.
 * @param[in] active [bool] Draws the accent border that marks an explicitly overridden channel.
 * @param[in] dt_ps [PHOENIX::Type::real] Current timestep in ps; lower bound of time-based cadences.
 * @param[in] width [float] Field width in pixels; zero uses Layout::fieldMd().
 * @param[in,out] activated [bool*] When non-null, OR-ed with whether the user just began editing.
 * @return [bool] True when the value changed.
 */
[[nodiscard]] bool cadenceValueField( const char* id, PHOENIX::Cadence& c, bool active, PHOENIX::Type::real dt_ps,
                                      float width = 0.f, bool* activated = nullptr );

/**
 * @brief it / ps / walltime combo of a Cadence. Switching to iterations rounds the magnitude to a whole count.
 * @param[in] id [const char*] ImGui id prefix; the combo id is `##unit<id>`.
 * @param[in,out] c [PHOENIX::Cadence&] Cadence whose `unit` is edited.
 * @param[in] compact [bool] Drops the arrow button, so a table cell holds just the unit name.
 * @param[in,out] activated [bool*] When non-null, OR-ed with whether the user just began interacting.
 * @return [bool] True when the unit changed.
 */
[[nodiscard]] bool cadenceUnitCombo( const char* id, PHOENIX::Cadence& c, bool compact = false,
                                     bool* activated = nullptr );

/**
 * @brief Editor for a unit-aware Cadence: a drag-or-edit magnitude field, an
 * it/ps/s combo and, for a simulation-time cadence, an `exactly` toggle.
 *
 * Never mutates @p cur; returns the edited copy so the caller commits it under
 * ScopedSolverPause. When @p active the magnitude frame gets an accent border to mark
 * an explicitly overridden channel.
 * Iterations are a whole count of at least one; time-based cadences are clamped to at least
 * @p dt_ps, so they stay positive.
 * @param[in] id [const char*] ImGui id prefix of the magnitude field and unit combo.
 * @param[in] cur [const PHOENIX::Cadence&] Cadence to edit; never modified.
 * @param[in] active [bool] True when the channel is explicitly overridden, which draws the accent border.
 * @param[in] dt_ps [PHOENIX::Type::real] Current timestep in ps; the lower bound for time-based cadences.
 * @param[in] show_exact [bool] Offer the `exactly` toggle (shown only while the unit is ps): without it a tick fires at the first step at or past its time, with it the run takes one shorter step to land on it.
 * @return [CadenceEdit] The edited copy, whether it changed and whether the user just began editing.
 */
[[nodiscard]] CadenceEdit cadenceEditor( const char* id, const PHOENIX::Cadence& cur, bool active,
                                         PHOENIX::Type::real dt_ps = 0.0, bool show_exact = true );

/**
 * @brief Editor for one registry parameter bound to a live SystemParameters.
 *
 * Renders the widget matching the descriptor's ParamType (combo for Int-with-choices; every
 * boolean as the themed switch) without a visible label ("##name"), so the caller lays out the
 * display name first. A valid edit is returned WITHOUT being applied; callers commit it under
 * ScopedSolverPause via d.set. Restart-required descriptors still return the proposed value and
 * the caller shows a restart prompt. An out-of-range edit returns nullopt, sets @p invalid (red
 * border and tooltip) and keeps the offending text in a per-descriptor buffer until corrected.
 * @p active / @p deactivated report the ImGui item gesture so the caller can coalesce a drag into
 * one timeline event.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] Registry descriptor naming the parameter and its type.
 * @param[in] sys [PHOENIX::SystemParameters&] Parameters the live value is read from; not modified.
 * @param[in,out] invalid [bool&] Set to true when the entered value is out of range.
 * @param[in] staged [const PHOENIX::ParamValue*] Staged value shown instead of the live one, or nullptr.
 * @param[in,out] active [bool*] Optional output set while the item is being edited.
 * @param[in,out] deactivated [bool*] Optional output set on the frame the edit ends.
 * @return [std::optional<PHOENIX::ParamValue>] The new valid value, or nullopt when nothing changed or the edit is invalid.
 */
std::optional<PHOENIX::ParamValue> editParameterValue( const PHOENIX::ParameterDescriptor& d,
                                                       PHOENIX::SystemParameters& sys,
                                                       bool& invalid,
                                                       const PHOENIX::ParamValue* staged = nullptr,
                                                       bool* active = nullptr,
                                                       bool* deactivated = nullptr );

/**
 * @brief Small toggle button tinted with base_color while active.
 * label_on may be nullptr to reuse label_off in both states.
 * @param[in] label_off [const char*] Label shown when the state is off.
 * @param[in] label_on [const char*] Label shown when the state is on.
 * @param[in,out] state [bool&] Toggled on click.
 * @param[in] base_color [ImVec4] Tint applied while the state is on.
 * @return [bool] True when the state changed.
 */
[[nodiscard]] bool toggleButton( const char* label_off, const char* label_on, bool& state, ImVec4 base_color );

/**
 * @brief Buttons that carry an action's weight: @p accentButton (forwards to buttonPrimary) is a window's PRIMARY
 * action, @p dangerButton (forwards to buttonDanger) a destructive one (stop, delete, reset).
 *
 * Both size to their label unless a size is passed; behaviour is otherwise exactly
 * ImGui::Button.
 * @param[in] label [const char*] Button text.
 * @param[in] size [const ImVec2&] Button size in pixels; a zero component sizes to the label.
 * @return [bool] True when the button was clicked.
 */
bool accentButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );
/**
 * @brief Buttons that carry an action's weight: @p accentButton (forwards to buttonPrimary) is a window's PRIMARY
 * action, @p dangerButton (forwards to buttonDanger) a destructive one (stop, delete, reset).
 *
 * Both size to their label unless a size is passed; behaviour is otherwise exactly
 * ImGui::Button.
 * @param[in] label [const char*] Button text.
 * @param[in] size [const ImVec2&] Button size in pixels; a zero component sizes to the label.
 * @return [bool] True when the button was clicked.
 */
bool dangerButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief ON/OFF switch widget (drawn switch, not a checkbox). Returns true on click;
 * `v` already reflects the new state when it returns true.
 * @param[in] id [const char*] ImGui id of the switch.
 * @param[in,out] v [bool&] State toggled on click.
 * @return [bool] True when the state changed.
 */
[[nodiscard]] bool toggleSwitch( const char* id, bool& v );

/**
 * @brief Reusable modal message box. @p id doubles as the window title (ImGui strips
 * the "##" suffix); the caller opens it once via ImGui::OpenPopup(id).
 *
 * A fixed content width keeps TextWrapped from collapsing into ~6-char lines (the
 * AlwaysAutoResize quirk). Returns true when the user dismissed the box (OK / close),
 * so the caller can drop the underlying event.
 * A fixed content width keeps TextWrapped from collapsing to a handful of characters per line
 * inside an AlwaysAutoResize modal.
 * @param[in] id [const char*] Popup id, also the title; opened by the caller with ImGui::OpenPopup().
 * @param[in] message [const char*] Wrapped message text.
 * @param[in] ok_label [const char*] Text of the dismiss button.
 * @return [bool] True on the frame the box is dismissed.
 */
bool renderMessageBox( const char* id, const char* message, const char* ok_label = "OK" );

/**
 * @brief Reusable modal confirm box (OK/Cancel), same protocol as renderMessageBox.
 * The caller should clear its armed flag when the result is not Open.
 */
enum class ConfirmResult {
    Open,      ///< the box is still displayed.
    Confirmed, ///< the user accepted.
    Cancelled, ///< the user dismissed the box.
};

/**
 * @brief Reusable modal confirm box with OK and Cancel.
 * @param[in] id [const char*] Popup id, also the title; opened by the caller with ImGui::OpenPopup().
 * @param[in] message [const char*] Wrapped message text.
 * @return [ConfirmResult] Open while shown, Confirmed on OK, Cancelled on dismissal.
 */
ConfirmResult renderConfirmBox( const char* id, const char* message );

/**
 * @brief "|.|^2 / |.| / Re / Im / arg" display-mode combo. Width must be set by caller.
 * @param[in] id [const char*] ImGui id of the combo.
 * @param[in,out] mode_int [int&] DisplayMode index; updated on selection.
 * @return [bool] True when the selection changed.
 */
[[nodiscard]] bool displayModeCombo( const char* id, int& mode_int );

/**
 * @brief Strip the "##id" or "###id" suffix from an ImGui window title.
 * @param[in] title [const std::string&] Window title that may end in "##id" or "###id".
 * @return [std::string] @p title without its id suffix.
 */
std::string stripImGuiId( const std::string& title );

/**
 * @brief Two-digit scientific formatting used in parameter summaries.
 * @param[in] in [Type::real] Value to format.
 * @return [std::string] Value formatted in scientific notation with two fractional digits.
 */
std::string formatScientific( Type::real in );

template <typename C>
/**
 * @brief The last min(n, size()) elements as a contiguous vector.
 * @tparam C Container type with size(), operator[] and value_type.
 * @param[in] c [const C&] Container to read.
 * @param[in] n [size_t] Maximum number of trailing elements to copy.
 * @return [std::vector<typename C::value_type>] The last min(@p n, size) elements in order.
 */
auto lastN( const C& c, size_t n ) -> std::vector<typename C::value_type> {
    const size_t total = c.size();
    const size_t w     = std::min( n, total );
    return { c.begin() + ( total - w ), c.end() };
}

template <typename T>
/**
 * @brief Drops the oldest elements from a deque until it holds at most @p max_size.
 * @tparam T Element type of the deque.
 * @param[in,out] dq [std::deque<T>&] Deque to trim in place.
 * @param[in] max_size [size_t] Maximum number of elements to keep.
 */
void trimFront( std::deque<T>& dq, size_t max_size ) {
    while ( dq.size() > max_size ) dq.pop_front();
}

}

#endif
