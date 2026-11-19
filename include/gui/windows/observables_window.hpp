#pragma once

/**
 * @file observables_window.hpp
 * @brief Observables window: user-defined scalar figures of merit over the grid.
 *
 * Observables are scalar reductions of an expression over matrices and system
 * parameters; they are declared by the system's `-- Observables --` section or
 * defined live here.
 */

#ifdef SFML_RENDER

#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kObservablesWindowId = "Observables##obs"; ///< ImGui window id of the Observables window.

/**
 * @brief Window that defines observables and plots their accumulated series.
 */
class ObservablesWindow {
   public:
    bool open = false; ///< whether the window is shown

    /**
     * @brief Draws the define form and the accumulated series.
     * A successfully added observable also turns on the stats output channel, so a
     * short or steady run still samples it. The status line is coloured by matching
     * the engine's error wording, which is the only failure signal the add call
     * returns.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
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

    /**
     * @brief Render the series plot and per-observable selection state.
     * Every series is snapshotted under the display lock before the table is drawn,
     * so a row can be deleted safely once the table is closed; only the newest
     * kMaxPlotSamples samples are plotted.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderSeries( GuiContext& ctx );
};

}

#endif
