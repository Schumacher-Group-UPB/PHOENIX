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
 * Driven entirely by the ParameterRegistry (typed getters/setters) for layout,
 * validation, and apply. Every applied edit pauses the solver and marks the
 * kernel parameters dirty so the solver picks the changes up safely.
 *
 * Editing has two modes. "Live Apply" on applies each edit immediately (pausing
 * the solver, as before). Live Apply off (the default) stages edits in
 * `pending_`, tints their field soft yellow and shows a per-row reset button;
 * "Apply Now" commits the whole batch. A restart-required parameter can never be
 * applied to a running solver, so it still raises the restart prompt.
 */
class ParametersWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the Parameters window body. */
    void render( GuiContext& ctx );

    /**
     * @brief Capture the current values as the "Revert to Default" baseline. Called at
     *        startup (GuiApp) with the resolved startup parameters; render() also
     *        captures lazily if this was never called.
     */
    void initDefaults( SystemParameters& sys ) { captureDefaults( sys ); }

   private:
    /**
     * @brief Snapshot of every runtime-updatable value at startup (the CLI defaults,
     *        since defaults are baked in). In-memory only.
     */
    void captureDefaults( SystemParameters& sys );
    std::map<std::string, ParamValue> saved_defaults_; ///< captured default values

    /** @brief Stable key for a descriptor's staged/default maps. */
    static std::string keyOf( const ParameterDescriptor& d );

    /** @brief Live Apply toggle + Apply Now, drawn at the top of the window. */
    void renderLiveApplyHeader( GuiContext& ctx );

    /** @brief The staged value for a descriptor, or nullptr when it has none. */
    const ParamValue* stagedValue( const ParameterDescriptor& d ) const;

    /**
     * @brief Route a proposed value: apply it live, or stage it (Live Apply off).
     *        Used by the generic editor and by the special combo editors.
     * @param coalesce true while a continuous edit gesture (drag/typed field) is
     *        in progress, so the timeline records one event for the whole gesture.
     */
    void proposeParameter( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v,
                           bool coalesce = false );

    /**
     * @brief Apply one value to the live solver (or record that it needs a restart).
     *        Single apply path shared by live edits and Apply Now.
     */
    void commitParameter( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v,
                          bool coalesce = false );

    /** @brief Unit-aware sub-editor for a real parameter (value + optional unit suffix). */
    void renderUnitEditor( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief Commit every staged change and clear the staging buffer. */
    void applyPending( GuiContext& ctx );

    /** @brief Whether Live Apply is on (edits apply immediately). Off by default. */
    bool live_apply_ = false;
    /** @brief Edits staged while Live Apply is off, keyed by keyOf(). */
    std::map<std::string, ParamValue> pending_;

    /** @brief Unit editor state, keyed by keyOf(): the raw text typed and the
     *         resulting base-unit readout (e.g. "= 1000 mum"). */
    std::map<std::string, std::string> unit_text_;
    std::map<std::string, std::string> unit_result_;

    /** @brief ImSpinner animation phase for the Live Apply indicator. */
    float spinner_nextdot_ = 0.f;

    /**
     * @brief Per-category section expand/collapse state (indexed by ParamCategory).
     *        All expanded by default.
     */
    std::array<bool, 10> category_open_ = { true, true, true, true, true, true, true, true, true, true };

    /** @brief Label column for one parameter row (caller draws the editor in the same row). */
    void renderParamLabel( const ParameterDescriptor& d, float label_col );

    /** @brief Backend combo populated from BackendRegistry::all() (restart-required). */
    void renderBackendCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief RNG engine combo (philox/curand), applied live under ScopedSolverPause. */
    void renderRngEngineCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief Stochastic noise type combo (gauss/random/perlin), applied live. */
    void renderNoiseTypeCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief CUDA device combo populated from Compute::Device (restart-required). */
    void renderDeviceCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief dt_schedule summary row (count + sparkline) with a button that opens
     *         the dedicated dt Schedule window. */
    void renderDtScheduleEditor( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief Restart-required changes pending user acknowledgement. */
    std::vector<std::string> pending_restart_list_; ///< "name (value)" entries
    std::string restart_msg_; ///< message shown in the restart popup
    /** @brief Render the restart-required acknowledgement popup. */
    void renderRestartPopup();
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
