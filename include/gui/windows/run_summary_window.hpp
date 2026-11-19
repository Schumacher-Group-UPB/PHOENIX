#pragma once

/**
 * @file run_summary_window.hpp
 * @brief "Run Summary" window: the final statistics of the last finished run.
 *
 * Unlike the run-control windows, this window owns a COPY of everything it shows,
 * captured once at the stop boundary while the solver and matrix registry are still
 * alive. That is what lets the end-of-run numbers outlive the run.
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
 * @note @p is_complex decides which fields are meaningful: a real-valued matrix has no
 * imaginary part, so the UI reports its value range instead of an Im range.
 */
struct RunSummaryMatrixRow {
    std::string                          label;       ///< matrix label at capture time
    bool                                 is_complex = true; ///< complex vs. real-valued matrix
    PHOENIX::Analysis::MatrixStatsFrame  stats;       ///< strided final-frame statistics

    std::vector<Type::complex> complex_data; ///< Full final values, kept only when no result panel already shows this matrix. "View" moves them into a new result panel, so the summary does not double the memory while the panel is open.
    std::vector<Type::real>    real_data; ///< Full final real values, kept under the same condition as complex_data.

    int panel_id = 0; ///< Result panel currently showing this matrix, or 0 when none.
};

/**
 * @brief Everything the Run Summary window displays.
 *
 * Plain data, no pointers into the session, the solver or the registry. Filled by
 * capture() and read by render(); reset() clears it on the next launch.
 */
struct RunSummaryData {
    bool        valid     = false; ///< whether a finished run has been captured
    bool        failed    = false; ///< session ended in the Failed state
    bool        completed = false; ///< reached t_max (as opposed to stopped early)
    std::string error;             ///< session error, when failed

    double        t_reached = 0.0; ///< simulation time reached, in ps
    double        t_max     = 0.0; ///< requested end time, in ps
    double        dt        = 0.0; ///< final timestep, in ps
    std::uint64_t iterations = 0;  ///< total completed solver iterations

    double        preparation_s = 0.0; ///< first-step preparation (JIT + warm-up)
    double        wall_s        = 0.0; ///< steady-state wall clock, excluding preparation
    double        steady_sim_s  = 0.0; ///< simulation time covered by the steady window
    std::uint64_t steady_iters  = 0;   ///< iterations covered by the steady window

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

    std::vector<RunSummaryMatrixRow> matrices; ///< one row per available matrix

    std::vector<int> related_panels; ///< Panel ids belonging to this run: every panel frozen at the stop plus every result panel opened from the summary. @note Dismiss closes exactly these, never a result kept from an earlier run.
};

/**
 * @brief "Run Summary" window.
 * @note `open` is persisted by the layout, toggled by the Analysis menu and auto-set
 * when a run finishes. The window is data-only, so it is valid in both Setup and
 * Running mode.
 */
class RunSummaryWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Snapshots the finished run's clock, memory and per-matrix statistics.
     * Reaching t_max is the only completion signal that survives a stop, because a
     * manual Stop and a natural end both fold the worker to Finished; the clock is
     * what tells them apart. The TimeIt values are the stored steady-state ones the
     * CLI summary reads, so they stay frozen once the worker halts. The matrix scan
     * holds the display lock, the same footing as freezePanelsAsResults(), and links
     * a matrix to the panel this stop froze instead of copying its buffer twice.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters, solver control and analysis engine.
     * @param[in] frozen_panels [const std::vector<int>&] panel ids freezePanelsAsResults() just turned into result
     * panels; they belong to this run and are what Dismiss closes.
     * @warning MUST be called at the stop boundary, after finish()/freezePanelsAsResults()
     * and BEFORE MatrixRegistry::detach() destroys the host-mirror pointers. The worker
     * thread must already be joined. Takes the display lock for the matrix scan.
     */
    void capture( GuiContext& ctx, const std::vector<int>& frozen_panels );

    /**
     * @brief Drop the captured run (called when a new launch replaces the session).
     */
    void reset();

    /**
     * @brief Draws the outcome banner, the runtime card and the matrix table.
     * Closing drops the captured run: result panels hold their own copies, so they
     * survive. Dismiss closes exactly the ids recorded for this run, which is why a
     * result kept from an earlier run is never touched.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    /**
     * @brief Render one label/value row in the runtime card.
     * @param[in] label [const char*] Row label.
     * @param[in] value [const std::string&] Row value text.
     * @param[in] tooltip [const char*] Optional hover text for the label; null leaves the row plain.
     */
    void renderRow( const char* label, const std::string& value, const char* tooltip = nullptr );

    /**
     * @brief Draws the filterable per-matrix statistics table.
     * "View" moves the captured values into a new result panel and remembers its id,
     * so the summary owns no second copy while a panel shows the same matrix.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderMatrices( GuiContext& ctx );

    /**
     * @brief Plain-text form of the whole summary, for the Copy button and clipboard users.
     * @return [std::string] Multi-line report; ends with one line per captured matrix.
     */
    std::string toText() const;

    RunSummaryData data_;                 ///< captured run, owned by this window
    char           matrix_filter_[64] = ""; ///< substring filter on the matrix label
};

}

#endif
