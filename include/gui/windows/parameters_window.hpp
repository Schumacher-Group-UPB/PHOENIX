#pragma once

/**
 * @file parameters_window.hpp
 * @brief "Parameters" window: registry-driven live editing of runtime parameters.
 */

#ifdef SFML_RENDER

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

    /** @brief Label column for one parameter row (caller draws the editor on the same line). */
    void renderParamLabel( const ParameterDescriptor& d );

    /** @brief Iterator combo populated from the solver factory (restart-required). */
    void renderIteratorCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief Backend combo populated from BackendRegistry::all() (restart-required). */
    void renderBackendCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief RNG engine combo (philox/curand), applied live under ScopedSolverPause. */
    void renderRngEngineCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief Stochastic noise type combo (gauss/random/perlin), applied live. */
    void renderNoiseTypeCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief CUDA device combo populated from Compute::Device (restart-required). */
    void renderDeviceCombo( GuiContext& ctx, const ParameterDescriptor& d );

    /** @brief dt_schedule row editor (add/remove/sort), applied under ScopedSolverPause. */
    void renderDtScheduleEditor( GuiContext& ctx, const ParameterDescriptor& d );
    std::vector<std::pair<Type::real, Type::real>> schedule_edit_; ///< dt_schedule edit buffer
    bool schedule_synced_ = false; ///< whether the edit buffer was seeded

    /**
     * @brief A restart-required descriptor's new value.
     *
     * Applied directly in Setup edit context (nothing to restart before there is
     * a run) and turned into the "requires restart" prompt while a solver is
     * running.
     */
    void applyRestartParam( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v );

    /** @brief Restart-required change pending user acknowledgement. */
    std::optional<std::pair<std::string, std::string>> pending_restart_;
    std::string restart_msg_; ///< message shown in the restart popup
    /** @brief Render the restart-required acknowledgement popup. */
    void renderRestartPopup();
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
