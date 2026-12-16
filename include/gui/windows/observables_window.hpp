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
#include <vector>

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
     * @brief Draws the empty state or the series table and plot, with the define form above.
     * A successfully added observable also turns on the stats output channel, so a
     * short or steady run still samples it. The status line is coloured by whether the
     * add call returned an index.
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
    bool        status_is_error_ = false; ///< whether status_ reports a failed add

    /**
     * @brief One observable's recorded series, copied under the display lock.
     */
    struct ObsData {
        int                 index = -1;       ///< Engine row of the observable.
        std::string         name, reducer, key; ///< Name, reducer and output key.
        std::vector<double> times, values;    ///< Newest samples of the series.
    };

    /**
     * @brief Draws the define form: aligned labelled fields and the Add button.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderDefineForm( GuiContext& ctx );

    /**
     * @brief Registers the observable described by the form with the analysis engine.
     * Updates status_ with the engine's message, clears the name on success and turns on
     * the stats output channel.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void addObservable( GuiContext& ctx );

    /**
     * @brief Draws the bounded table of defined observables with a remove button per row.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] data [const std::vector<ObsData>&] Series snapshot to list.
     * @return [bool] True when a row was removed this frame, so the caller skips the rest of the frame.
     */
    bool renderTable( GuiContext& ctx, const std::vector<ObsData>& data );

    /**
     * @brief Draws the series plot: one selected observable or all overlaid.
     * @param[in] data [const std::vector<ObsData>&] Series snapshot to plot.
     */
    void renderPlot( const std::vector<ObsData>& data );

    /**
     * @brief Render the series table and plot.
     * Every series is snapshotted under the display lock before the table is drawn,
     * so a row can be deleted safely once the table is closed; only the newest
     * kMaxPlotSamples samples are plotted. Requires an engine with at least one observable.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderSeries( GuiContext& ctx );
};

}

#endif
