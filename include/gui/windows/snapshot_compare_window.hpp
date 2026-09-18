#pragma once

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

// Side-by-side + difference comparison of in-memory state (A2 subplan 04,
// D-A2-12/13/14). Two linked 2D field views (A and B), a computed
// difference/phase panel, and a scalar metric readout. Every side picks its own
// source: a stored snapshot / the live solver state / a loaded `.phoenix`
// snapshot.
//
// READ-ONLY: probing live state is done under a ScopedSolverPause (a consistent
// host copy is captured, never a GPU pointer); nothing here mutates solver
// state or the snapshot list.
//
// Rendered through the shared colorization path (pixel_blit.hpp) and the shared
// overlay widgets (applyZoomPanInteraction / drawColorbar / drawAxisTicks) —
// it does NOT fork a second renderer.
class SnapshotCompareWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

    // Open the window comparing the given snapshot (left side) against the live
    // state (when a solver exists), else against an empty right side. Ids are
    // the snapshot-list indices.
    void openCompareSnapshot( GuiContext& ctx, int snapshot_index );

   private:
    // The source of one side.
    enum class SourceType { None, Snapshot, Live, Project };
    struct Side {
        SourceType type  = SourceType::None;
        int        index = -1; // snapshot-list / project-snapshot index
    };

    // Which matrix field is compared (shared by both sides).
    enum class FieldId { WfPlus = 0, WfMinus = 1, RvPlus = 2, RvMinus = 3 };

    // One selectable field: a snapshot vector plus its declared-matrix label.
    struct FieldEntry {
        FieldId     id;
        std::string label;
    };

    // Build the field list from the active system document's declared `state`
    // matrices (mapped onto the snapshot vectors). Falls back to the legacy four
    // when nothing maps, so the window stays usable for an unknown system.
    std::vector<FieldEntry> buildFieldEntries() const;

    // Resolve one side's host field data + grid + human label. Returns false
    // when unavailable (no solver for Live, empty disk-only snapshot, a field
    // the source does not carry). Live is captured under a solver pause.
    bool resolveSide( GuiContext& ctx, const Side& s, FieldId field,
                      Type::host_vector<Type::complex>& out,
                      std::size_t& N_c, std::size_t& N_r, std::string& label );

    // Rebuild the A/B/difference images and the metric table from the current
    // source/field/view selections. Called only when dirty_.
    void rebuild( GuiContext& ctx );

    // Display mode used to colorize the difference field.
    DisplayMode deltaDisplayMode() const;

    // Downsample `full` (N_c×N_r) to a capped display grid for rendering, so a
    // huge lattice never allocates a full-res vertex grid. Nearest-neighbour
    // sampling; metrics always use the FULL field, never this.
    Type::host_vector<Type::complex> makeDisplayField( const Type::host_vector<Type::complex>& full,
                                                       std::size_t N_c, std::size_t N_r,
                                                       int& ds_c, int& ds_r ) const;

    // One side-by-side field image, applying shared zoom/pan on `interactive`.
    void renderFieldCanvas( GuiContext& ctx, PixelImage& img, ImVec2 avail, bool interactive,
                            const Type::host_vector<Type::complex>& data,
                            double vmin, double vmax, DisplayMode mode );

    // Side source selector + view controls. Returns true on change.
    bool renderSourceCombo( GuiContext& ctx, const char* id, Side& side );

    Side             side_a_, side_b_;
    FieldId          field_ = FieldId::WfPlus;
    int              field_int_ = 0; // combo index (== FieldId)

    int  colormap_idx_ = -1; // -1 == auto
    int  display_mode_ = 0;  // DisplayMode int (Abs2/../Phase)
    bool square_aspect_ = true;
    bool fft_shift_     = false;
    bool log_scale_     = false;
    bool show_colorbar_   = true;
    bool show_axis_ticks_ = false;

    // Shared zoom/pan (the "linked" part of side-by-side).
    float zoom_ = 1.0f, pan_u_ = 0.0f, pan_v_ = 0.0f;

    // Plot-region fraction of the available height, adjusted by the draggable
    // divider between the plots and the metrics table.
    float plot_split_ = 0.42f;

    // Live-source auto-refresh (mirrors the FFT recompute cadence pattern).
    bool         live_refresh_   = false;
    FftCadence   refresh_cadence_; // every_frame + interval_s
    FftTimePoint refresh_last_{};
    float        spinner_nextdot_ = 0.f;
    float        spinner_phase_   = 0.f;

    // Difference config.
    int  delta_kind_    = 0;  // Analysis::DeltaKind index
    int  delta_display_ = 0;  // for Complex delta: 0=|.|, 1=|.|², 2=Re
    bool normalize_     = false;

    // Resolved A/B field data (full grid, for metrics) and their capped display
    // versions (for rendering).
    Type::host_vector<Type::complex> a_data_, b_data_;
    Type::host_vector<Type::complex> a_disp_, b_disp_, delta_disp_;
    int   a_dw_ = 0, a_dh_ = 0, b_dw_ = 0, b_dh_ = 0, delta_dw_ = 0, delta_dh_ = 0;
    std::size_t a_N_ = 0, a_Nr_ = 0, b_N_ = 0, b_Nr_ = 0;
    std::string a_label_, b_label_;
    double      a_raw_min_ = 0.0, a_raw_max_ = 1.0;
    double      b_raw_min_ = 0.0, b_raw_max_ = 1.0;
    double      delta_raw_min_ = 0.0, delta_raw_max_ = 1.0;

    PixelImage img_a_, img_b_, img_delta_;
    bool       dirty_ = true;
    bool       has_a_ = false, has_b_ = false, has_delta_ = false;
    Analysis::FieldComparison metrics_;
    bool                      metrics_valid_ = false;

    // Display images cap their resolution to this so a huge grid never
    // allocates a full-res vertex grid: the field is nearest-neighbour down-
    // sampled to a kMaxDim_×kMaxDim_ display grid (metrics still use the full
    // field). The matrix-panel path keeps the full WxH image instead and uses a
    // stride; this tool pins the image size because it holds three of them.
    static constexpr std::size_t kMaxDim_ = 512;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
