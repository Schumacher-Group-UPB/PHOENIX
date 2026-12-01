#pragma once

/**
 * @file mode_window.hpp
 * @brief Mode-projection window: overlap of a state matrix with a reference mode.
 *
 * The reference mode comes from a matrix file, a matrix built in the envelope editor,
 * a saved snapshot, the live state, or a recorded history frame.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "gui/history/history_index.hpp"
#include "misc/matrix_io.hpp"

namespace PHOENIX::Analysis {
class AnalysisEngine;
}

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kModeWindowId = "Mode##mode"; ///< ImGui window id of the Mode window.

/**
 * @brief Window that adds mode-projection tracks and plots their overlap and population.
 */
class ModeWindow {
   public:
    bool open = false; ///< whether the window is shown

    /**
     * @brief Draws the empty state or the track list and overlap plot, with the add form in a collapsible section above.
     * A reference saved from an envelope editor arrives through
     * `ctx.saved_mode_reference` and is cleared on the frame it is consumed, so the
     * field never outlives the form it seeds. In-memory sources are captured into
     * `preview_` as well as handed to the engine, so the thumbnail shows the exact
     * matrix that was added.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    int  matrix_ = 0; ///< state matrix to project
    int  source_ = 0; ///< 0=file 1=built 2=snapshot 3=live 4=history
    char ref_path_[512] = ""; ///< Path of the reference matrix file for the file source.
    char tag_[64]       = ""; ///< Label for the next added track; empty selects a generated label.
    std::string comp_   = "abs"; ///< `comp`: transform applied to the state before projection.
    int         every_  = 1;     ///< `every`: sample every N cadence hits.
    std::string out_    = "mode"; ///< `out`: file-name suffix of the track's CSV.
    int  selected_      = 0; ///< Index of the track selected in the list for the results plots.

    int snap_idx_ = 0;                            ///< snapshot list index
    int snap_key_idx_ = 0;                        ///< snapshot state-component index
    int hist_key_idx_ = 0, hist_frame_idx_ = 0;   ///< history key/frame selection
    bool history_scanned_ = false;                ///< whether history_ was scanned

    std::string status_;            ///< last add status

    PHOENIX::Output::MatrixData preview_; ///< Parsed reference preview (file / built / snapshot / live / history).
    bool        preview_valid_ = false; ///< True when preview_ holds the reference about to be added.
    std::string preview_key_; ///< what preview_ currently holds (path or a tag)
    std::string preview_error_; ///< Reason the preview could not be loaded, or empty.

    PHOENIX::Gui::HistoryIndex history_; ///< lazy index of the run's history frames

    /**
     * @brief Adopts a reference path saved by an envelope editor, once, then clears it.
     * @param[in,out] ctx [GuiContext&] GUI context holding `saved_mode_reference`.
     */
    void consumeSavedReference( GuiContext& ctx );

    /**
     * @brief Draws the add-track form: matrix, reference source and its fields, processing, labels, Add button and preview.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine the track is added to.
     */
    void renderAddForm( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Draws the fields of the selected reference source (file, envelope build, snapshot, live, history).
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderReferenceFields( GuiContext& ctx );

    /**
     * @brief Draws the snapshot and snapshot-component pickers of the snapshot source.
     * @param[in,out] ctx [GuiContext&] Context supplying the snapshot store.
     */
    void renderSnapshotFields( GuiContext& ctx );

    /**
     * @brief Draws the key and frame pickers of the history source, scanning the history directory once.
     * @param[in,out] ctx [GuiContext&] Context supplying the file handler and grid extents.
     */
    void renderHistoryFields( GuiContext& ctx );

    /**
     * @brief Builds the reference from the form and registers the mode track with the engine.
     * Updates status_ and turns on the stats output channel on success.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine the track is added to.
     */
    void addTrack( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Reloads the reference preview when a file-backed source points at a different path.
     */
    void refreshPreview();

    /**
     * @brief Draws the reference preview heatmap, or the reason it could not be loaded.
     */
    void renderPreview();

    /**
     * @brief Lists the tracks with a delete button per row.
     * The row to remove is noted during the list pass and deleted once the list box
     * is closed, so the store is never mutated while it is being read.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderList( GuiContext& ctx );
    /**
     * @brief Plots overlap and population for the selected track.
     * The series are copied under the display lock and only the newest
     * kMaxPlotSamples samples are plotted.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderResults( GuiContext& ctx );
    /**
     * @brief Loads @p path into the preview, recording the reason when it fails.
     * @param[in] path [const std::string&] Reference matrix file to load.
     */
    void refreshPreviewFromFile( const std::string& path );

    /**
     * @brief Fill @p out from the active source. Returns false + @p err on failure.
     * A snapshot that only exists on disk is loaded into RAM on demand, which is
     * why that source needs a live run. The history index is scanned once and
     * reused across calls.
     * @param[in,out] ctx [GuiContext&] Context supplying the snapshot store, engine and file handler.
     * @param[in,out] out [PHOENIX::Output::MatrixData&] Receives the reference; cleared first.
     * @param[in,out] err [std::string&] Receives a user-facing reason when the build fails.
     * @return [bool] false when the source could not produce a reference.
     */
    bool buildReference( GuiContext& ctx, PHOENIX::Output::MatrixData& out, std::string& err );
};

}

#endif
