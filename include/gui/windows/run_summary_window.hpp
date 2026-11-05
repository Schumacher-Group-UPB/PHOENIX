#pragma once

/**
 * @file run_summary_window.hpp
 * @brief "Run Summary" window: the final statistics of the last finished run.
 *
 * Unlike the run-control windows, this window owns a COPY of everything it
 * shows. It is captured once, at the stop boundary, while the solver and the
 * matrix registry are still alive; afterwards the solver is destroyed and the
 * window keeps rendering from its own data. That is what lets the end-of-run
 * numbers outlive the run, exactly like a result panel does for matrix values.
 */

#ifdef SFML_RENDER

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "analysis/matrix_stats.hpp"
#include "core/types.hpp"
#include "gui/core/window_frame.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Final statistics of one matrix, captured at the stop boundary.
 *
 * `is_complex` decides which fields are meaningful: a real-valued matrix has
 * no imaginary part, so the UI reports its value range instead of an Im range.
 */
struct RunSummaryMatrixRow {
    std::string                          label;       ///< matrix label at capture time
    bool                                 is_complex = true; ///< complex vs. real-valued matrix
    PHOENIX::Analysis::MatrixStatsFrame  stats;       ///< strided final-frame statistics

    /**
     * @brief Full final values, kept only when no result panel already shows
     *        this matrix. "View" moves them into a new result panel, so the
     *        summary does not double the memory while the panel is open.
     */
    std::vector<Type::complex> complex_data;
    std::vector<Type::real>    real_data;

    /** @brief Result panel currently showing this matrix, or 0 when none. */
    int panel_id = 0;
};

/**
 * @brief Everything the Run Summary window displays.
 *
 * Plain data, no pointers into the session, the solver or the registry. Filled
 * by capture() and read by render(); reset() clears it on the next launch.
 */
struct RunSummaryData {
    bool        valid     = false; ///< whether a finished run has been captured
    bool        failed    = false; ///< session ended in the Failed state
    bool        completed = false; ///< reached t_max (as opposed to stopped early)
    std::string error;             ///< session error, when failed

    // ---- run / integration ------------------------------------------------
    double        t_reached = 0.0; ///< simulation time reached, in ps
    double        t_max     = 0.0; ///< requested end time, in ps
    double        dt        = 0.0; ///< final timestep, in ps
    std::uint64_t iterations = 0;  ///< total completed solver iterations

    // ---- performance ------------------------------------------------------
    double        preparation_s = 0.0; ///< first-step preparation (JIT + warm-up)
    double        wall_s        = 0.0; ///< steady-state wall clock, excluding preparation
    double        steady_sim_s  = 0.0; ///< simulation time covered by the steady window
    std::uint64_t steady_iters  = 0;   ///< iterations covered by the steady window

    // ---- configuration ----------------------------------------------------
    int         N_c = 0, N_r = 0;              ///< grid dimensions
    int         subgrid_c = 0, subgrid_r = 0;  ///< subgrid layout
    double      L_x = 0.0, L_y = 0.0;          ///< physical box size at capture time
    double      device_mb = 0.0, host_mb = 0.0; ///< peak matrix memory
    std::size_t retained_bytes = 0;             ///< memory held by result panels
    std::string backend;                        ///< compute backend name
    std::string precision;                      ///< JIT precision ceiling
    std::string rng_engine;                     ///< RNG engine name
    std::string random_seed;                    ///< RNG seed, formatted
    std::string device_name;                    ///< selected device name
    std::string output_path;                    ///< per-run output directory

    // ---- matrices ---------------------------------------------------------
    std::vector<RunSummaryMatrixRow> matrices; ///< one row per available matrix

    /**
     * @brief Panel ids belonging to this run: every panel frozen at the stop
     *        plus every result panel opened from the summary. Dismiss closes
     *        exactly these, never a result kept from an earlier run.
     */
    std::vector<int> related_panels;
};

/**
 * @brief "Run Summary" window.
 *
 * `open` is the window open flag (persisted by the layout, toggled by the
 * Analysis menu and auto-set when a run finishes). The window is data-only, so
 * it is valid in both Setup and Running mode.
 */
class RunSummaryWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Snapshot the finished run's statistics.
     *
     * MUST be called at the stop boundary, after finish()/freezePanelsAsResults()
     * and BEFORE MatrixRegistry::detach() destroys the host-mirror pointers.
     * The worker thread must already be joined. Takes the display lock for the
     * matrix scan, exactly like the panel freeze does.
     *
     * @param frozen_panels panel ids freezePanelsAsResults() just turned into
     *        result panels. They belong to this run and are what Dismiss closes.
     */
    void capture( GuiContext& ctx, const std::vector<int>& frozen_panels );

    /** @brief Drop the captured run (called when a new launch replaces the session). */
    void reset();

    /** @brief Render the window body. */
    void render( GuiContext& ctx );

   private:
    /** @brief Render one label/value row in the runtime card. */
    void renderRow( const char* label, const std::string& value, const char* tooltip = nullptr );

    /** @brief Render the per-matrix statistics table. */
    void renderMatrices( GuiContext& ctx );

    /** @brief Plain-text form of the whole summary, for the Copy button and clipboard users. */
    std::string toText() const;

    RunSummaryData data_;                 ///< captured run, owned by this window
    char           matrix_filter_[64] = ""; ///< substring filter on the matrix label
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
