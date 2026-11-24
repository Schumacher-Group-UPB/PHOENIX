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
 * Editing has two modes. "Live Apply" on applies each edit immediately. Live Apply off
 * (the default) stages edits in `pending_`, tints their field soft yellow and shows a
 * per-row reset button; "Apply Now" commits the whole batch.
 * @note A restart-required parameter can never be applied to a running solver, so it
 * still raises the restart prompt.
 */
class ParametersWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the pinned editing header, the category cards and the defaults card.
     * The editing-mode card sits outside the scrolling child, so a long key list
     * cannot scroll "Apply Now" out of reach. Rows are grouped by category in a
     * first pass, which lets each section size its label column from the rows it
     * will draw; launch directives, keys owned by other windows and fields whose
     * feature is off are filtered out, while feature-specific fields are shown
     * disabled. A field that is no longer held ends its timeline gesture, so the
     * next drag starts a fresh event. Reverting to defaults also clears the staging
     * buffer, whose entries were made against the old baseline.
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
     * Single apply path shared by live edits and Apply Now.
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
     * @brief Live Apply toggle + Apply Now, drawn at the top of the window.
     * Turning Live Apply on commits anything staged while it was off, so the two
     * paths cannot leave a value silently pending.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderLiveApplyHeader( GuiContext& ctx );

    /**
     * @brief The staged value for a descriptor, or nullptr when it has none.
     * @param[in] d [const ParameterDescriptor&] Descriptor to look up.
     * @return [const ParamValue*] The staged value, or nullptr when none is staged.
     */
    const ParamValue* stagedValue( const ParameterDescriptor& d ) const;

    /**
     * @brief Route a proposed value: apply it live, or stage it (Live Apply off).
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

    bool live_apply_ = false; ///< Whether Live Apply is on (edits apply immediately). Off by default.
    std::map<std::string, ParamValue> pending_; ///< Edits staged while Live Apply is off, keyed by keyOf().

    std::map<std::string, std::string> unit_text_; ///< Unit editor raw text and base-unit readout (e.g. "= 1000 mum"), by keyOf().
    std::map<std::string, std::string> unit_result_; ///< Evaluated value or error text shown under the unit editor, by keyOf().

    float spinner_nextdot_ = 0.f; ///< ImSpinner animation phase for the Live Apply indicator.

    std::array<bool, 10> category_open_ = { true, true, true, true, true, true, true, true, true, true }; ///< Per-category section expand state (indexed by ParamCategory); all open.

    /**
     * @brief Label column for one parameter row (caller draws the editor in the same row).
     * @param[in] d [const ParameterDescriptor&] Descriptor whose display name is drawn.
     * @param[in] label_col [float] Width available for the name, in pixels.
     */
    void renderParamLabel( const ParameterDescriptor& d, float label_col );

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
