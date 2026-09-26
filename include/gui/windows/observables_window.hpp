#pragma once

/**
 * @file observables_window.hpp
 * @brief Observables window: user-defined figures of merit over the grid.
 *
 * Observables are scalar reductions of an expression over matrices and system
 * parameters (`abs2(psi) * gamma_c`, `abs(psi)`, ...). They can be declared by
 * the system's `-- Observables --` section or defined live here; the engine
 * samples and accumulates them on the `stats` channel.
 */

#ifdef SFML_RENDER

#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kObservablesWindowId = "Observables##obs";

class ObservablesWindow {
   public:
    bool open = false; ///< whether the window is shown

    /** @brief Render one frame (no-op when closed). */
    void render( GuiContext& ctx );

   private:
    bool show_all_   = false; ///< overlay every observable in one plot
    int  selected_   = 0;     ///< selected observable row

    char        name_[64]  = "";    ///< add-form name
    char        expr_[512] = "";    ///< add-form expression
    int         reducer_   = 0;     ///< 0=sum 1=mean 2=max 3=min 4=absmax
    int         key_       = 0;     ///< 0=scalar 1=analysis
    int         every_     = 1;     ///< analysis-key sample cadence
    std::string status_;            ///< last add status

    void renderAddControls( GuiContext& ctx );
    void renderSeries( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
