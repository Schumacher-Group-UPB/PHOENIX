#pragma once

/**
 * @file parameters_window.hpp
 * @brief "Parameters" window: registry-driven live editing of runtime parameters.
 */

#ifdef SFML_RENDER

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Parameters" window: live editing of all runtime-updatable parameters.
 *
 * Driven entirely by the ParameterRegistry for layout, validation and apply. Every
 * applied edit pauses the solver and marks the kernel parameters dirty so the solver
 * picks the changes up safely.
 *
 * Editing has two modes, chosen with the Staged/Live switch. "Live" applies each edit
 * immediately. "Staged" (the default) holds edits in `pending_`, tints their field soft
 * yellow and shows a per-row reset button; Apply commits the whole batch and Discard drops it.
 * Each section lists its rows as label | value | unit, and the filter field narrows them.
 * @note A restart-required parameter can never be applied to a running solver, so it
 * still raises the restart prompt.
 */
class ParametersWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the pinned editing header, the filtered section cards and the defaults card.
     * The header sits outside the scrolling child, so a long key list cannot scroll the
     * Staged/Live switch or Apply out of reach. While a filter is active every matching
     * section is shown open without changing its remembered expand state.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief Capture the current values as the "Revert to Default" baseline.
     * @param[in,out] sys [SystemParameters&] Parameters whose current values are captured.
     * @note Called at startup (GuiApp) with the resolved startup parameters; render()
     * also captures lazily if this was never called.
     */
    void initDefaults( SystemParameters& sys ) { captureDefaults( sys ); }

    /**
     * @brief Apply one value to the live solver (or record that it needs a restart).
     * Single apply path shared by live edits and Apply.
     * Pre-launch the value is simply written, because the next launch is built from
     * it. Dirty marking is debounced so a slider drag coalesces into a single
     * re-bake, recompile and graph recapture. The RNG engine is special-cased: the
     * switch rebuilds the device RNG from the current seed. Clearing the noise needs
     * an explicit buffer clear, or the last generated field stays in the matrix for
     * a later re-enable to read. An edit that changes a guard re-evaluates the guard
     * map and may reallocate device storage, so the GUI registries are rebuilt in
     * lockstep.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters, solver and registries.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the parameter being applied.
     * @param[in] v [const ParamValue&] Value to apply.
     * @param[in] coalesce [bool] true while a continuous edit gesture is in progress, so the
     *        timeline records one event for the whole gesture.
     * @note A restart-required key cannot be applied mid-run. It is collected in
     * pending_restart_list_ and raised as one prompt for the whole batch.
     */
    void commitParameter( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v,
                          bool coalesce = false );

   private:
    /**
     * @brief Snapshots the current values as the "Revert to Default" baseline.
     * @param[in,out] sys [SystemParameters&] Parameters whose current values are captured.
     */
    void captureDefaults( SystemParameters& sys );
    std::map<std::string, ParamValue> saved_defaults_; ///< captured default values

    /**
     * @brief Stable key used by the staging and default maps.
     * @param[in] d [const ParameterDescriptor&] Descriptor to key.
     * @return [std::string] Key identifying the descriptor in the staging and default maps.
     */
    static std::string keyOf( const ParameterDescriptor& d );

    /**
     * @brief The pinned editing header: the filter field, the Staged/Live switch and the staged-change bar.
     * Staged is the default and the tinted fields mark what is held. While changes are staged the
     * bar shows their count with Apply and Discard. Switching to Live commits anything staged
     * first, so the two paths cannot leave a value silently pending.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderEditModeBar( GuiContext& ctx );

    /**
     * @brief The rows of one parameter section, in registry order.
     */
    struct Group {
        ParamCategory                           cat;  ///< Section the rows belong to.
        std::vector<const ParameterDescriptor*> rows; ///< Descriptors drawn in the section.
    };

    /**
     * @brief Collects the editable rows into sections, applying the visibility rules and the filter.
     * Launch directives, keys owned by other windows and fields whose feature is off are left out;
     * feature-specific fields are kept and drawn disabled. The filter matches the name, the CLI key
     * and the section title, ignoring case.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters and the edit context.
     * @return [std::vector<Group>] Non-empty sections in order of first appearance; the rows of one category share one section even when the registry lists them apart.
     */
    std::vector<Group> collectGroups( GuiContext& ctx ) const;

    /**
     * @brief Draws one section as a label | value | unit | revert table.
     * Each value is drawn once, in its editable field; the unit sits in its own column. The label column shrinks (to at least six characters) so the field keeps a medium-width minimum.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] group [const Group&] Section to draw.
     * @param[in,out] any_invalid [bool&] Set when a field holds an out-of-range entry.
     */
    void renderGroupTable( GuiContext& ctx, const Group& group, bool& any_invalid );

    /**
     * @brief Draws the editor of one parameter, tinted while its value is staged.
     * A field that is no longer held ends its timeline gesture, so the next drag starts a fresh event.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] d [const ParameterDescriptor&] Descriptor to edit.
     * @param[in,out] any_invalid [bool&] Set when the field holds an out-of-range entry.
     */
    void renderValueCell( GuiContext& ctx, const ParameterDescriptor& d, bool& any_invalid );

    /**
     * @brief The unit cell of a row; a click opens a popup to enter the value with its own unit.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the row.
     * @param[in] unit [const std::string&] Unit text of the row; empty draws nothing.
     */
    void renderUnitCell( GuiContext& ctx, const ParameterDescriptor& d, const std::string& unit );

    /**
     * @brief The Save as Default and Revert to Default card, with the invalid-value warning.
     * Reverting also clears the staging buffer, whose entries were made against the old baseline.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] any_invalid [bool] Whether any field holds an out-of-range entry.
     */
    void renderDefaultsBar( GuiContext& ctx, bool any_invalid );

    /**
     * @brief The staged value for a descriptor, or nullptr when it has none.
     * @param[in] d [const ParameterDescriptor&] Descriptor to look up.
     * @return [const ParamValue*] The staged value, or nullptr when none is staged.
     */
    const ParamValue* stagedValue( const ParameterDescriptor& d ) const;

    /**
     * @brief Route a proposed value: apply it live, or stage it (Staged mode).
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters and solver.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the edited parameter.
     * @param[in] v [const ParamValue&] Proposed new value.
     * @param[in] coalesce [bool] true while a continuous edit gesture is in progress, so the
     * timeline records one event for the whole gesture.
     */
    void proposeParameter( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v,
                           bool coalesce = false );



    /**
     * @brief Unit-aware sub-editor for a real parameter (value + optional unit suffix).
     * The raw text is kept per key so a half-typed quantity survives the frame, and
     * the parsed result is shown underneath; a rejected suffix leaves the staged
     * value untouched.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the real parameter.
     */
    void renderUnitEditor( GuiContext& ctx, const ParameterDescriptor& d );

    /**
     * @brief Commits every staged change through the single apply path, then clears it.
     * The registry is walked rather than the staging map, so the apply order is
     * stable and does not depend on hash ordering.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters and solver.
     */
    void applyPending( GuiContext& ctx );

    bool live_apply_ = false; ///< Whether the Live mode is on (edits apply immediately). Off by default, which is the Staged mode.
    std::map<std::string, ParamValue> pending_; ///< Edits staged while the Staged mode is on, keyed by keyOf().

    std::map<std::string, std::string> unit_text_; ///< Unit editor raw text and base-unit readout (e.g. "= 1000 mum"), by keyOf().
    std::map<std::string, std::string> unit_result_; ///< Evaluated value or error text shown under the unit editor, by keyOf().

    char filter_[64] = {}; ///< Filter text; sections and rows that do not match are hidden.

    std::array<bool, 10> category_open_ = { true, true, true, true, true, true, true, true, true, true }; ///< Per-category section expand state (indexed by ParamCategory); all open.

    /**
     * @brief Label column for one parameter row (caller draws the editor in the same row).
     * @param[in] d [const ParameterDescriptor&] Descriptor whose tooltip is shown on hover.
     * @param[in] label [const std::string&] Text drawn, truncated with an ellipsis when wider than the column.
     * @param[in] label_col [float] Width available for the name, in pixels.
     */
    void renderParamLabel( const ParameterDescriptor& d, const std::string& label, float label_col );

    /**
     * @brief Fills the backend combo from the compiled-in backend list.
     * The entries come from BackendRegistry::all(), so a build that enables another
     * backend lists it with no GUI change; any change here needs a restart.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters and backend list.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the backend parameter.
     */
    void renderBackendCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /**
     * @brief Fills the RNG engine combo with what the active backend can build.
     * The list is BackendRegistry::rngEnginesFor(), the same one the CLI validator
     * uses, so the GUI cannot offer a choice the CLI would reject.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters and backend.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the RNG engine parameter.
     */
    void renderRngEngineCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /**
     * @brief Draws the noise-type picker, disabled while noise is off.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the noise-type parameter.
     */
    void renderNoiseTypeCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /**
     * @brief Fills the device combo from the selected backend's device list.
     * Devices are enumerated through the active backend, not CUDA: under the Vulkan
     * backend this is what the loader sees, which can be a different set and order.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the live parameters and backend.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the device parameter.
     */
    void renderDeviceCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /**
     * @brief dt_schedule summary row (count + sparkline), with a button opening the
     * dt Schedule window.
     * The dt Schedule window owns the editing buffer, so the schedule is decoded
     * from the live value every frame to keep this summary in step with edits made
     * there.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the dt_schedule parameter.
     */
    void renderDtScheduleEditor( GuiContext& ctx, const ParameterDescriptor& d );

    std::vector<std::string> pending_restart_list_; ///< "name (value)" entries awaiting acknowledgement
    std::string restart_msg_; ///< message shown in the restart popup
    /**
     * @brief Raises the restart-required acknowledgement popup when entries are pending.
     */
    void renderRestartPopup();
};

}

#endif
