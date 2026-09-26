#pragma once

/**
 * @file mode_window.hpp
 * @brief Mode-projection window: overlap of a state matrix with a reference mode.
 *
 * The reference mode can come from a matrix file, a matrix built in the envelope
 * editor (saved into the workspace), a saved snapshot, the live state, or a
 * recorded history frame. The engine accumulates the complex overlap and
 * population over time.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "gui/history/history_index.hpp"
#include "misc/matrix_io.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kModeWindowId = "Mode##mode";

class ModeWindow {
   public:
    bool open = false; ///< whether the window is shown

    /** @brief Render one frame (no-op when closed). */
    void render( GuiContext& ctx );

   private:
    int  matrix_ = 0; ///< state matrix to project
    int  source_ = 0; ///< 0=file 1=built 2=snapshot 3=live 4=history
    char ref_path_[512] = "";
    char tag_[64]       = "";
    int  selected_      = 0;

    int snap_idx_ = 0;                            ///< snapshot list index
    int snap_key_idx_ = 0;                        ///< snapshot state-component index
    int hist_key_idx_ = 0, hist_frame_idx_ = 0;   ///< history key/frame selection
    bool history_scanned_ = false;                ///< whether history_ was scanned

    std::string status_;            ///< last add status
    float       results_h_ = 280.f; ///< draggable height of the results pane (px)

    /** @brief Parsed reference preview (file / built / snapshot / live / history). */
    PHOENIX::Output::MatrixData preview_;
    bool        preview_valid_ = false;
    std::string preview_key_; ///< what preview_ currently holds (path or a tag)
    std::string preview_error_;

    PHOENIX::Gui::HistoryIndex history_; ///< lazy index of the run's history frames

    void renderSourceInputs( GuiContext& ctx );
    void renderList( GuiContext& ctx );
    void renderResults( GuiContext& ctx );
    void refreshPreviewFromFile( const std::string& path );

    /** @brief Fill @p out from the active source. Returns false + @p err on failure. */
    bool buildReference( GuiContext& ctx, PHOENIX::Output::MatrixData& out, std::string& err );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
