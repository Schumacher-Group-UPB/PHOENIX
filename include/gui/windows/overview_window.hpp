#pragma once

/**
 * @file overview_window.hpp
 * @brief "Overview" window: envelope histories, plots and per-matrix statistics.
 */

#ifdef SFML_RENDER

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "gui/core/window_frame.hpp"
#include "gui/panels/matrix_panel_state.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX {
class SystemParameters;
class Envelope;
}

namespace PHOENIX::Gui {

struct GuiContext;
class SolverControl;

/**
 * @brief Temporal envelope amplitude history (|env|, Re, Im summed over groups),
 *        one entry per active envelope type (pump / pulse / potential).
 */
struct EnvelopeHistory {
    std::string       label;        ///< envelope slot label
    std::deque<float> times;        ///< simulation times of the samples
    std::deque<float> values;       ///< |temporal_envelope| (abs) summed over groups
    std::deque<float> values_re;    ///< Re(temporal_envelope) summed over groups
    std::deque<float> values_im;    ///< Im(temporal_envelope) summed over groups
    int hist_window = 1024; ///< samples shown (set in bulk by the Overview's Window control)
};

/**
 * @brief One envelope history per active envelope type, sampled per frame.
 */
class EnvelopeHistorySet {
   public:
    std::vector<EnvelopeHistory> histories; ///< one history per active envelope type

    /**
     * @brief Shared ring-buffer capacity for every envelope history. The per-history
     *        `hist_window` is the display window only — a distinct feature — so the
     *        user can raise the retained depth without changing what is shown.
     *        No hard ceiling: bounded only by memory / the int range.
     */
    int max_hist = 1024;

    /** @brief Create one history per envelope type active in this simulation. */
    void build( SystemParameters& sys );

    /**
     * @brief Record the current temporal envelope amplitudes. Reads the solver-thread
     *        written temporal_envelope under the display lock (see sample()).
     */
    void sample( SystemParameters& sys, SolverControl& ctl );

    /**
     * @brief Trim every history's deques to @p cap (immediate buffer shrink — a paused
     *        solver would otherwise keep the oversized deques until the next push).
     */
    void trimTo( int cap );
};

/**
 * @brief Per-matrix min/max/mean stats, sampled from the synced host mirrors.
 *
 * One entry per MatrixRegistry row (labels kept in step with the registry),
 * values FIFO-ringed so the Overview window can show both the current value and
 * a short history.
 */
struct MatrixStatsEntry {
    std::string       label;       ///< matrix label
    int               engine_idx = -1; ///< index into the session's stats store (-1 = mirror only)
    std::deque<float> times;      ///< simulation times of the samples
    std::deque<float> max_abs;    ///< max |z|
    std::deque<float> max_abs2;   ///< max |z|^2
    std::deque<float> min_re, max_re; ///< min / max Re
    std::deque<float> min_im, max_im; ///< min / max Im
    std::deque<float> mean_abs;   ///< mean |z|
    std::uint64_t     engine_version = 0; ///< store append version last mirrored (copy gating)
    static constexpr int kMaxHist = 512; ///< per-series ring capacity
};

/**
 * @brief Per-matrix statistics series backing the Overview window's matrix table.
 */
class MatrixStatsSeries {
   public:
    /**
     * @brief (Re)create one entry per registry row. Called on session launch, after
     *        MatrixRegistry::build().
     */
    void rebuild( GuiContext& ctx );

    /**
     * @brief Record the current min/max/mean for every available matrix under the
     *        display lock, at a bounded cadence and a bounded (strided) scan.
     */
    void sample( GuiContext& ctx );

    std::vector<MatrixStatsEntry> entries; ///< one entry per registry row

   private:
    static constexpr int kSampleEvery = 2; ///< frames between scans
    int                  counter_ = 0;     ///< frame counter for the scan cadence
    /**
     * @brief Whether the store entities were registered for the currently open
     * Overview. Registration happens when the window opens, so a run that never
     * opens the Overview pays no per-matrix device reductions (E1 subplan 05).
     */
    bool                 registered_ = false;
};

/**
 * @brief "Overview" window: the plots and envelope histories, plus a
 *        max/min/mean readout for every available matrix.
 */
class OverviewWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the Overview window body. */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body). Single source for rendering and
     *        for the screenshot candidate list.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

   private:
    /** @brief Render the envelope-history plots. */
    void renderEnvelopes( GuiContext& ctx );
    /** @brief Render the per-matrix panels. */
    void renderPanels( GuiContext& ctx );
    /** @brief Render the per-matrix statistics table. */
    void renderMatrices( GuiContext& ctx );

    bool  show_matrix_history_ = false;         ///< per-matrix history mini-plots
    float matrix_hist_window_ = 128.f;          ///< samples per matrix mini-plot

    // ---- Envelopes tab ------------------------------------------------------
    /** @brief Component toggles (CompBits) shared by every envelope card. */
    unsigned    env_mask_    = CompAbs | CompRe | CompIm;
    bool        env_normalize_ = false; ///< divide each card by its own max |z|
    bool        env_shared_y_  = false; ///< one value range for all cards
    AxisFollow  env_follow_{ true, true }; ///< per-card X/Y follow (auto scale)
    int         env_window_sel_ = 0;    ///< index into envWindowPresets()
    char        env_filter_[64] = "";   ///< substring filter on the slot label

    // ---- Panels tab ---------------------------------------------------------
    int        panel_window_sel_ = 0;   ///< index into envWindowPresets()
    AxisFollow panel_follow_{ true, true };

    // ---- Matrices tab -------------------------------------------------------
    char mat_filter_[64] = "";          ///< substring filter on the matrix label

    /** @brief Collapsed-toolbar group flags (one per bubble; several may be open). */
    bool card_cap_ = false;

    /**
     * @brief Height of the scrolling list pane below the controls, shared by the
     *        three tabs; 0 = fill the remaining space (before the user drags the
     *        divider).
     */
    float list_h_ = 0.f;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
