#pragma once

#ifdef SFML_RENDER

/**
 * @file envelope_edit_state.hpp
 * @brief UI state for the envelope editor panels.
 */

#include <cstdint>
#include <string>
#include <vector>
#include "imgui.h"
#include "core/types.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Single temporal component editing state. A spatial layer (component) may
 * carry several of these; they are summed on the host into the layer's amp.
 */
struct TemporalComponentEdit {
    int   type_idx = 0; ///< 0=constant, 1=gauss, 2=iexp, 3=cos
    /** @brief t0 = time offset, sigma = temporal width, freq = oscillation frequency. */
    float t0 = 0.f, sigma = 1.f, freq = 0.f;
};

/**
 * @brief Noise settings for a NOISE-LAYER component. A component is EITHER a spatial
 * envelope layer OR a noise layer — never both — so there is no `enabled` flag
 * here: `SpatialComponentEdit::is_noise_layer` is the single source of truth.
 */
struct NoiseState {
    float    amplitude          = 0.1f; ///< noise amplitude.
    int      type_idx           = 0;    ///< 0=Uniform, 1=Gaussian, 2=Correlated
    float    correlation_length = 1.0f; ///< same units as L_x / L_y
    int      seed               = 0;    ///< 0 = new random each rebuild
    uint32_t last_used_seed     = 0;    ///< stored after each preview; apply reuses it
};

/** @brief Per-component spatial editing state. */
struct SpatialComponentEdit {
    /** @brief amp = amplitude, width_x/width_y = gaussian widths. */
    float amp = 1.f, width_x = 1.f, width_y = 1.f;
    /** @brief x/y = centre, exponent = super-gaussian power. */
    float x = 0.f, y = 0.f, exponent = 1.f;
    /** @brief k0_x/k0_y = carrier momentum components. */
    float k0_x = 0.f, k0_y = 0.f;
    int   m = 0; ///< topological charge (0 = none)
    /** @brief Shape (0=gauss, 1=sech, 2=lorentz, 3=disk, 4=parabola,
     *  5=sinc, 6=exp, 7=lattice, 8=cross) plus modifier flags combined into
     *  the "gauss+ring+..." type string. */
    int  shape_idx     = 0;
    bool flag_ring     = false;
    bool flag_normalize = false;
    bool flag_outerExp = false;
    bool flag_local    = false;
    int behavior_idx = 0;     ///< index into kBehaviorNames (see envelope_model.hpp)
    int   ads_idx   = 0;      ///< pseudo-adaptive timestep: 0=none, 1=auto, 2=value
    float ads_value = 0.0f;   ///< pseudo-adaptive timestep value when ads_idx==2.
    /**
     * @brief Per-term spatial movement over time (the `move` keyword).
     * move_idx: 0=none, 1=linear, 2=orbit, 3=oscillate, 4=rotate. The arity and
     * meaning of move_p1..p4 depend on the kind (see Gui::kMoveArity).
     */
    int   move_idx = 0;               ///< movement kind index.
    float move_p1 = 0.f, move_p2 = 0.f, move_p3 = 0.f, move_p4 = 0.f; ///< movement parameters.
    /** Custom move (kind 5): flat `t,x,y` points (inline) and/or a file path. */
    std::vector<float> move_points;
    std::string        move_path;     ///< custom move file ("" = inline points).
    /**
     * @brief Per-component temporal components (summed on the host into the layer amp).
     * Always at least one entry; a layer with several `time` clauses keeps them
     * all here.
     */
    std::vector<TemporalComponentEdit> temporals;
    bool locked = false;  ///< prevent editing and dragging this component via the UI
    bool enabled = true;  ///< toggling off skips this component in preview and apply (without deleting)
    /**
     * @brief Noise layer: static noise applied first (before envelope components).
     * A component is EITHER a spatial envelope layer OR a noise layer; regular
     * layers carry no noise.
     */
    bool is_noise_layer = false;
    /**
     * @brief Link toggles (Shape / Placement / Phase & momentum): when on, editing the
     * primary field (Width X / Center X / k0_x) writes its partner too.
     */
    bool link_width = false, link_center = false, link_k0 = false;
    /** @brief Per-component noise settings (meaningful only for noise layers) */
    NoiseState noise;
};

/** @brief Full envelope editor panel state. */
struct EnvelopeEditorPanel {
    /** @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay. */
    EnvelopeEditorPanel() = default;
    EnvelopeEditorPanel( const EnvelopeEditorPanel& ) = delete;
    EnvelopeEditorPanel& operator=( const EnvelopeEditorPanel& ) = delete;
    EnvelopeEditorPanel( EnvelopeEditorPanel&& ) noexcept = default;
    EnvelopeEditorPanel& operator=( EnvelopeEditorPanel&& ) noexcept = default;
    ~EnvelopeEditorPanel() = default;

    int         panel_id = 0;      ///< stable unique panel id.
    bool        open     = true;   ///< whether the panel window is open.
    std::string title;             ///< ImGui window title.
    ImGuiID     saved_dock_id = 0; ///< last known dock node.

    int selected_target = 0; ///< index into the envelope registry

    /**
     * @brief Slot-level compute strategy: 0=auto, 1=cached, 2=device.
     * Auto resolves to device when any component moves; the explicit override
     * rides on Envelope::compute_mode.
     */
    int compute_mode_idx = 0;

    std::vector<SpatialComponentEdit> components; ///< the panel's spatial components.
    int selected_component = -1;                  ///< index of the selected component, or -1.

    /**
     * @brief Collapsible-section open state for the component editor. Shape and
     * Placement default open; the rest closed. Persists across component
     * switches (driven with ImGui::SetNextItemOpen + write-back).
     */
    bool sec_shape = true, sec_place = true, sec_phase = false,
         sec_behavior = false, sec_temporal = false, sec_movement = false;
    bool move_plot_open = false; ///< Movement section: trajectory plot expanded.

    PixelImage preview;                  ///< CPU-computed via Envelope::calculate
    bool       preview_dirty = true;     ///< whether the preview must be rebuilt.

    /** @brief Preview display options (mirrors MatrixPanel) */
    DisplayMode preview_mode     = DisplayMode::Abs2; ///< complex-value reduction.
    int         colormap_idx     = -1;                ///< -1 = auto.
    bool        use_manual_range = false;             ///< use manual_min/manual_max.
    /** @brief manual_min/manual_max = fixed colormap range. */
    double      manual_min = 0.0, manual_max = 1.0;
    bool        log_scale = false; ///< log10 display transform.

    /**
     * @brief Zoom/pan (same logic as MatrixPanel)
     * zoom_scale = image zoom, pan_u/pan_v = pan in logical UV space.
     */
    float zoom_scale = 1.f, pan_u = 0.f, pan_v = 0.f;
    bool  square_aspect = false; ///< letterbox so grid pixels appear square

    /** @brief Right-panel preview tab: Spatial = 0, Temporal = 1. */
    enum class PreviewTab { Spatial = 0, Temporal = 1 };
    PreviewTab active_preview_tab = PreviewTab::Spatial; ///< the selected tab.

    /**
     * @brief Spatial preview evaluation. Static: sum of the raw spatial parts of every
     * temporal group (all groups weight 1). Time: each group is multiplied by
     * its temporal envelope at a preview time, i.e. the superposition the
     * simulation actually drives.
     */
    bool  preview_time_mode    = false; ///< false = static sum, true = time-weighted
    bool  preview_follow_sim   = true;  ///< time mode: use the current simulation t
    float preview_time         = 0.f;   ///< time mode: fixed preview time when not following

    /**
     * @brief Temporal preview. Curves are plotted per component AND as a superposition
     * (complex sum of the components' temporal envelopes).
     */
    bool temporal_show_superpos = true; ///< also plot the complex superposition.
    bool  temporal_auto_range = true;   ///< auto-fit the time range.
    float temporal_t_lo = 0.f;          ///< manual time range lower bound.
    float temporal_t_hi = 10.f;         ///< manual time range upper bound.
    bool temporal_show_abs = true;      ///< show the |.| curve.
    bool temporal_show_re  = true;      ///< show the Re curve.
    bool temporal_show_im  = true;      ///< show the Im curve.
    int temporal_n_steps = 200;         ///< sample points per curve

    /**
     * @brief Interactive drag state.
     * DragMode: None = idle, Move = dragging, ResizeX/ResizeY = resizing an edge.
     */
    enum class DragMode { None, Move, ResizeX, ResizeY };
    DragMode drag_mode        = DragMode::None; ///< current drag gesture.
    int      drag_component   = -1;             ///< component being dragged, or -1.
    ImVec2   drag_start_mouse = {};             ///< mouse position at drag start.
    /** @brief drag_start_x/y = centre at drag start, drag_start_wx/wy = widths at drag start. */
    float    drag_start_x = 0.f, drag_start_y = 0.f;
    float    drag_start_wx = 0.f, drag_start_wy = 0.f;

    std::string last_apply_status; ///< last apply/preview status message.

    /**
     * @brief Reference-build mode (opened by the Mode window's "Build matrix…").
     * When set, the panel offers "Save as mode reference…", which evaluates the
     * panel's envelope to a standalone host grid and writes it into the workspace
     * (no device target required). The saved path is handed back through
     * GuiContext::saved_mode_reference.
     */
    bool        reference_mode = false; ///< build a standalone reference matrix
    std::string reference_name;         ///< default file stem for the saved reference

    bool live_apply        = false; ///< every preview rebuild is immediately pushed to the GPU matrix
    bool live_apply_warned = false; ///< set after the user confirms the first-use warning

    /** @brief Matrix snapshot (current device data, loaded when no source envelope) */
    std::vector<Type::complex> matrix_snapshot;                 ///< current matrix data.
    bool                       matrix_snapshot_is_real = false; ///< whether the snapshot is real-valued.

    /**
     * @brief Revision history (one entry per Apply). The temporal state is stored
     * per-component inside SpatialComponentEdit.
     */
    struct Revision {
        std::string                       label; ///< "Rev N  (t=X ps)"
        std::vector<SpatialComponentEdit> components; ///< the component state at this revision.
    };
    std::vector<Revision> revisions;        ///< revision history (one entry per Apply).
    int selected_revision = -1;             ///< selected revision index, or -1.
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
