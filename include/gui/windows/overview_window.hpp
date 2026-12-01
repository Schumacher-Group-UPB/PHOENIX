#pragma once

/**
 * @file overview_window.hpp
 * @brief "Overview" window: the run hub (state, key numbers, quick actions) plus envelope, panel and matrix histories.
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
 * @brief Coarse state of the displayed run, shared by the Overview hub and the menu bar readout.
 */
enum class RunState { Idle, Paused, Running, Diverged };

/**
 * @brief Derives the run state from the session and the solver control.
 * @param[in] ctx [const GuiContext&] GUI context; the session's divergence flag wins over everything else.
 * @return [RunState] Diverged when the last run's state became non-finite, Idle without a solver, otherwise Paused or Running.
 */
RunState runState( const GuiContext& ctx );

/**
 * @brief Display word of a run state.
 * @param[in] state [RunState] State to name.
 * @return [const char*] "Idle", "Paused", "Running" or "Diverged".
 */
const char* runStateLabel( RunState state );

/**
 * @brief Text colour that signals a run state: success while running, warning when paused, danger when diverged, dim when idle.
 * @param[in] state [RunState] State to colour.
 * @return [ImVec4] Theme-aware colour.
 */
ImVec4 runStateColor( RunState state );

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

    int max_hist = 1024; ///< Shared ring-buffer capacity for every envelope history. @note The per-history `hist_window` is the display window only, so the user can raise the retained depth without changing what is shown. No hard ceiling: bounded only by memory and the int range.

    /**
     * @brief Create one history per envelope type active in this simulation.
     * @param[in,out] sys [SystemParameters&] Parameters naming the active envelope types.
     */
    void build( SystemParameters& sys );

    /**
     * @brief Records the current temporal envelope amplitudes for every slot.
     * temporal_envelope is rewritten by the solver thread every iteration, so the
     * read is guarded by the display mutex: resizing only happens under
     * ScopedSolverPause, and the guard keeps a torn read out. The lock attempt is
     * non-blocking — a solver publishing a frame must not freeze the GUI, and a
     * skipped sample is harmless because the next frame records the next point.
     * @param[in,out] sys [SystemParameters&] Parameters supplying the simulation time and envelopes.
     * @param[in,out] ctl [SolverControl&] Solver control whose display lock guards the sampling; the sample is skipped when the lock cannot be taken.
     * @note Reads the solver-thread written temporal_envelope under the display lock.
     */
    void sample( SystemParameters& sys, SolverControl& ctl );

    /**
     * @brief Trims every history to @p cap samples immediately.
     * @param[in] cap [int] Maximum samples kept per history; values below 10 are raised to 10.
     * @note Shrinks the buffer immediately: a paused solver would otherwise keep the
     * oversized deques until the next push.
     */
    void trimTo( int cap );
};

/**
 * @brief Per-matrix min/max/mean stats mirrored from the analysis engine.
 *
 * One entry per MatrixRegistry row, FIFO-ringed so the Overview can show both the
 * current value and a short history.
 */
struct MatrixStatsEntry {
    std::string       label;       ///< matrix label
    int               engine_idx = -1; ///< index into the session's stats store (-1 = not registered)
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
     * MatrixRegistry::build().
     * A stats channel is registered with the analysis engine for every matrix while
     * the window is open; the engine reduces on device where it can and on the
     * host otherwise. registered_ stays false while the window is closed, so the
     * first open registers again.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void rebuild( GuiContext& ctx );

    /**
     * @brief Copies the engine's per-matrix statistics series into the entries.
     * Nothing is needed while the window is closed, so the copies are skipped then,
     * and the stats channels are registered on the first open frame. The display
     * lock is taken non-blockingly: a publishing solver skips the sample instead of
     * stalling the GUI. Each series is copied only when its engine append version changed.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void sample( GuiContext& ctx );

    std::vector<MatrixStatsEntry> entries; ///< one entry per registry row

   private:
    bool                 registered_ = false; ///< Whether the store entities were registered for the currently open Overview. @note Registration happens when the window opens, so a run that never opens the Overview pays no per-matrix device reductions.
};

/**
 * @brief "Overview" window and run hub. The Run tab shows the run state, progress, key
 *        numbers, per-matrix health and tracker inventory with quick actions; the other tabs
 *        hold envelope histories, panel histories and per-matrix statistics.
 */
class OverviewWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the tab bar of the Overview window, with the Run hub as the first tab.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body). Single source for rendering and
     *        for the screenshot candidate list.
     * The labels keep their `##id` suffixes because those are the ImGui tab item
     * ids; changing them would orphan the ids a saved layout refers to.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @return [std::vector<TabPage>] Tab pages in display order.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

   private:
    /**
     * @brief Draws the Run hub: quick actions, state and progress, matrix health and tracker inventory.
     * Without a live run it shows an empty state that points to Setup.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRun( GuiContext& ctx );
    /**
     * @brief Draws the hub's quick-action toolbar: snapshot and an "Open" popover of analysis and data windows. Pause and stop stay in the Control window.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRunToolbar( GuiContext& ctx );
    /**
     * @brief Draws the run state word, the progress bar and a link to the Control window, which owns the rates, ETA and iteration count.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRunStatus( GuiContext& ctx );
    /**
     * @brief Draws the per-matrix health table (max and mean |z| of the latest sample).
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRunHealth( GuiContext& ctx );
    /**
     * @brief Draws the tracker inventory: counts of points, cuts and topology tracks with a button that opens the owning window.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderRunTrackers( GuiContext& ctx );

    /**
     * @brief Draws the envelope-history toolbar and one plot card per envelope slot.
     * Every visible card is built before any is drawn, because the shared-Y option
     * needs the whole set of value ranges up front.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderEnvelopes( GuiContext& ctx );
    /**
     * @brief Draws the envelope toolbar: window, components, scale, filter and the capacity popover.
     * Shrinking the capacity trims the deques under the display lock, since a paused solver
     * would otherwise keep the oversized buffers until its next push.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderEnvelopeToolbar( GuiContext& ctx );
    /**
     * @brief Draws the history-window toolbar and one card per open panel.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderPanels( GuiContext& ctx );
    /**
     * @brief Draws the filter toolbar and the per-matrix statistics card list.
     * The history-window control edits an int copy of the float member, because the
     * inline int widget needs an int field; the copy is clamped to the retained
     * capacity before it is written back.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderMatrices( GuiContext& ctx );

    /**
     * @brief Windowed, optionally normalised copy of one envelope history with its value range, drawn as one card.
     */
    struct EnvCard {
        const EnvelopeHistory* h = nullptr; ///< source history
        std::vector<float>     t, abs_v, re_v, im_v; ///< windowed samples
        double lo = 0.0, hi = 1.0; ///< padded value range of the shown components
        float  last_abs = 0.f, mean_abs = 0.f; ///< last and mean |z|
        int    total = 0; ///< samples retained in the source history
    };
    /**
     * @brief Rebuilds env_cards_ when the window, normalisation, components, filter or any history changed.
     * @param[in] histories [const std::vector<EnvelopeHistory>&] Source histories.
     * @param[in] win [int] Samples shown per card.
     */
    void rebuildEnvCards( const std::vector<EnvelopeHistory>& histories, int win );
    /**
     * @brief Draws one envelope card: title, readout and the component plot.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] c [const EnvCard&] Card to draw.
     * @param[in] shared_lo [double] Lower bound of the shared value range, used when env_shared_y_ is set.
     * @param[in] shared_hi [double] Upper bound of the shared value range, used when env_shared_y_ is set.
     */
    void drawEnvCard( GuiContext& ctx, const EnvCard& c, double shared_lo, double shared_hi );
    std::vector<EnvCard> env_cards_;   ///< cards rebuilt only when env_cards_key_ changes
    std::string          env_cards_key_; ///< window, normalisation, components, filter and per-history sample count and last time the cards were built for

    bool  show_matrix_history_ = false;         ///< per-matrix history mini-plots
    float matrix_hist_window_ = 128.f;          ///< samples per matrix mini-plot

    unsigned    env_mask_    = CompAbs | CompRe | CompIm; ///< Component toggles (CompBits) shared by every envelope card.
    bool        env_normalize_ = false; ///< divide each card by its own max |z|
    bool        env_shared_y_  = false; ///< one value range for all cards
    AxisFollow  env_follow_{ true, true }; ///< per-card X/Y follow (auto scale)
    int         env_window_sel_ = 0;    ///< index into envWindowPresets()
    char        env_filter_[64] = "";   ///< substring filter on the slot label

    int        panel_window_sel_ = 0;   ///< index into envWindowPresets()
    AxisFollow panel_follow_{ true, true }; ///< Follow flags of the panel-history plots.

    char mat_filter_[64] = "";          ///< substring filter on the matrix label


    float list_h_ = 0.f; ///< Height of the scrolling list pane below the controls, shared by the three tabs; 0 = fill the remaining space before the user drags the divider.
};

}

#endif
