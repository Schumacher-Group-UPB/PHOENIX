#pragma once

/**
 * @file snapshot_compare_window.hpp
 * @brief Side-by-side + difference comparison of snapshots and live state.
 */

#ifdef SFML_RENDER

#include <cstddef>
#include <string>
#include <vector>
#include "imgui.h"
#include "gui/widgets/plot_controls.hpp"
#include "analysis/snapshot_compare.hpp"
#include "gui/render/pixel_blit.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/windows/snapshot_manager.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Side-by-side + difference comparison of in-memory state.
 *
 * Two linked 2D field views (A and B), a computed difference/phase panel, and a
 * scalar metric readout. Every side picks its own source: a stored snapshot /
 * the live solver state / a loaded `.phoenix` snapshot.
 *
 * READ-ONLY: probing live state is done under a ScopedSolverPause (a consistent
 * host copy is captured, never a GPU pointer); nothing here mutates solver
 * state or the snapshot list.
 *
 * Rendered through the shared colorization path (pixel_blit.hpp) and the shared
 * overlay widgets (applyZoomPanInteraction / drawColorbar / drawAxisTicks) —
 * it does NOT fork a second renderer.
 */
class SnapshotCompareWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the comparison window body. */
    void render( GuiContext& ctx );

    /**
     * @brief Open the window comparing the given snapshot (left side) against the live
     *        state (when a solver exists), else against an empty right side. Ids are
     *        the snapshot-list indices.
     */
    void openCompareSnapshot( GuiContext& ctx, int snapshot_index );

   private:
    /** @brief The source of one side. */
    enum class SourceType {
        None,     ///< no source selected.
        Snapshot, ///< a stored snapshot from the snapshot list.
        Live,     ///< the live solver state.
        Project,  ///< a loaded `.phoenix` snapshot.
    };
    /** @brief Which source a side is showing and its index within that source. */
    struct Side {
        SourceType type  = SourceType::None; ///< source kind
        int        index = -1;               ///< snapshot-list / project-snapshot index
    };

    /** @brief Which matrix field is compared (shared by both sides). */
    enum class FieldId {
        WfPlus = 0,  ///< wavefunction plus component.
        WfMinus = 1, ///< wavefunction minus component.
        RvPlus = 2,  ///< reservoir plus component.
        RvMinus = 3, ///< reservoir minus component.
    };

    /** @brief One selectable field: a snapshot vector plus its declared-matrix label. */
    struct FieldEntry {
        FieldId     id;    ///< field identifier
        std::string label; ///< declared-matrix label
    };

    /**
     * @brief Build the field list from the active system document's declared
     *        `state` matrices (mapped onto the snapshot vectors).
     *
     * Falls back to the four standard fields when nothing maps, so the window
     * stays usable for an unknown system.
     */
    std::vector<FieldEntry> buildFieldEntries() const;

    /**
     * @brief Resolve one side's host field data + grid + human label.
     *
     * Returns false when unavailable (no solver for Live, empty disk-only
     * snapshot, a field the source does not carry). Live is captured under a
     * solver pause.
     */
    bool resolveSide( GuiContext& ctx, const Side& s, FieldId field,
                      Type::host_vector<Type::complex>& out,
                      std::size_t& N_c, std::size_t& N_r, std::string& label );

    /**
     * @brief Rebuild the A/B/difference images and the metric table from the
     *        current source/field/view selections.
     *
     * Called only when dirty_.
     */
    void rebuild( GuiContext& ctx );

    /** @brief Display mode used to colorize the difference field. */
    DisplayMode deltaDisplayMode() const;

    /**
     * @brief Downsample @p full (N_c×N_r) to a capped display grid for rendering,
     *        so a huge lattice never allocates a full-res vertex grid.
     *
     * Nearest-neighbour sampling; metrics always use the FULL field, never this.
     */
    Type::host_vector<Type::complex> makeDisplayField( const Type::host_vector<Type::complex>& full,
                                                       std::size_t N_c, std::size_t N_r,
                                                       int& ds_c, int& ds_r ) const;

    /** @brief One side-by-side field image, applying shared zoom/pan on @p interactive. */
    void renderFieldCanvas( GuiContext& ctx, PixelImage& img, ImVec2 avail, bool interactive,
                            const Type::host_vector<Type::complex>& data,
                            double vmin, double vmax, DisplayMode mode );

    /** @brief Side source selector + view controls. Returns true on change. */
    bool renderSourceCombo( GuiContext& ctx, const char* id, Side& side );

    Side             side_a_, side_b_;        ///< source of the A and B sides
    FieldId          field_ = FieldId::WfPlus; ///< compared field
    int              field_int_ = 0;           ///< combo index (== FieldId)

    int  colormap_idx_ = -1;     ///< -1 == auto
    int  display_mode_ = 0;      ///< DisplayMode int (Abs2/../Phase)
    bool square_aspect_ = true;  ///< keep a square aspect ratio
    bool fft_shift_     = false; ///< apply an FFT shift to the display
    bool log_scale_     = false; ///< use a log color scale
    bool show_colorbar_   = true;  ///< draw the colorbar
    bool show_axis_ticks_ = false; ///< draw axis ticks

    /** @brief Shared zoom/pan (the "linked" part of side-by-side). */
    float zoom_ = 1.0f, pan_u_ = 0.0f, pan_v_ = 0.0f;

    /**
     * @brief Plot-region fraction of the available height, adjusted by the draggable
     *        divider between the plots and the metrics table.
     */
    float plot_split_ = 0.42f;

    /** @brief Live-source auto-refresh (mirrors the FFT recompute cadence pattern). */
    bool         live_refresh_   = false;
    FftCadence   refresh_cadence_;       ///< every_frame + interval_s
    FftTimePoint refresh_last_{};        ///< time of the last live refresh
    float        spinner_nextdot_ = 0.f; ///< spinner dot phase
    float        spinner_phase_   = 0.f; ///< accumulated spinner rotation

    /** @brief Difference config. */
    int  delta_kind_    = 0;     ///< Analysis::DeltaKind index
    int  delta_display_ = 0;     ///< for Complex delta: 0=|.|, 1=|.|², 2=Re
    bool normalize_     = false; ///< normalize the difference field

    /**
     * @brief Resolved A/B field data (full grid, for metrics) and their capped display
     *        versions (for rendering).
     */
    Type::host_vector<Type::complex> a_data_, b_data_;
    Type::host_vector<Type::complex> a_disp_, b_disp_, delta_disp_;
    int   a_dw_ = 0, a_dh_ = 0, b_dw_ = 0, b_dh_ = 0, delta_dw_ = 0, delta_dh_ = 0; ///< display grid sizes
    std::size_t a_N_ = 0, a_Nr_ = 0, b_N_ = 0, b_Nr_ = 0; ///< full grid sizes
    std::string a_label_, b_label_;                        ///< side labels
    double      a_raw_min_ = 0.0, a_raw_max_ = 1.0;        ///< side A raw range
    double      b_raw_min_ = 0.0, b_raw_max_ = 1.0;        ///< side B raw range
    double      delta_raw_min_ = 0.0, delta_raw_max_ = 1.0; ///< difference raw range

    PixelImage img_a_, img_b_, img_delta_; ///< cached display images
    bool       dirty_ = true;              ///< whether a rebuild is pending
    bool       has_a_ = false, has_b_ = false, has_delta_ = false; ///< which images are valid
    Analysis::FieldComparison metrics_;    ///< last computed comparison metrics
    bool                      metrics_valid_ = false; ///< whether metrics_ is valid

    /**
     * @brief Display images cap their resolution to this so a huge grid never
     *        allocates a full-res vertex grid: the field is nearest-neighbour down-
     *        sampled to a kMaxDim_×kMaxDim_ display grid (metrics still use the full
     *        field). The matrix-panel path keeps the full WxH image instead and uses a
     *        stride; this tool pins the image size because it holds three of them.
     */
    static constexpr std::size_t kMaxDim_ = 512;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
