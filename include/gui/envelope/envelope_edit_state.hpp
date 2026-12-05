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
 * @brief Single temporal component editing state.
 *
 * A spatial layer may carry several of these; they are summed on the host into the
 * layer's amp.
 */
struct TemporalComponentEdit {
    int   type_idx = 0; ///< 0=constant, 1=gauss, 2=iexp, 3=cos
    float t0 = 0.f, sigma = 1.f, freq = 0.f; ///< t0 = time offset, sigma = temporal width, freq = oscillation frequency.
    std::string load_path; ///< `time load <file>`: a three-column `t real imag` table that replaces the generated profile; empty = generated.
};

/**
 * @brief Noise settings for a noise-layer component.
 *
 * A component is either a spatial envelope layer or a noise layer, never both, so
 * there is no `enabled` flag here: `SpatialComponentEdit::is_noise_layer` is the
 * single source of truth.
 */
struct NoiseState {
    float    amplitude          = 0.1f; ///< noise amplitude.
    int      type_idx           = 0;    ///< 0=Uniform, 1=Gaussian, 2=Correlated
    float    correlation_length = 1.0f; ///< same units as L_x / L_y
    int      seed               = 0;    ///< 0 = new random each rebuild
    uint32_t last_used_seed     = 0;    ///< stored after each preview; apply reuses it
};

/**
 * @brief Per-component spatial editing state.
 */
struct SpatialComponentEdit {
    float amp = 1.f, width_x = 1.f, width_y = 1.f; ///< amp = amplitude, width_x/width_y = gaussian widths.
    float x = 0.f, y = 0.f, exponent = 1.f; ///< x/y = centre, exponent = super-gaussian power.
    float k0_x = 0.f, k0_y = 0.f; ///< k0_x/k0_y = carrier momentum components.
    int   m = 0; ///< topological charge (0 = none)
    int  shape_idx     = 0; ///< Shape (0=gauss, 1=sech, 2=lorentz, 3=disk, 4=parabola, 5=sinc, 6=exp, 7=lattice, 8=cross) plus modifier flags combined into the "gauss+ring+..." type string.
    bool flag_ring     = false; ///< Type modifier "ring" (EnvType::Ring): the profile is multiplied by r², giving a ring.
    bool flag_normalize = false; ///< Type modifier "normalize" (EnvType::Normalize): the peak is divided by sqrt(2π·wx·wy).
    bool flag_outerExp = false; ///< Type modifier "outerExponent" (EnvType::OuterExponent): the exponent applies to the whole envelope, not only to the function argument.
    bool flag_local    = false; ///< Type modifier "local" (EnvType::Local): the grid is treated as -1..1 instead of -xmax..xmax.
    int behavior_idx = 0;     ///< index into behaviorNames() (see envelope_model.hpp)
    int   ads_idx   = 0;      ///< pseudo-adaptive timestep: 0=none, 1=auto, 2=value
    float ads_value = 0.0f;   ///< pseudo-adaptive timestep value when ads_idx==2.
    int   move_idx = 0;               ///< Per-term spatial movement over time (the `move` keyword). move_idx: 0=none, 1=linear, 2=orbit, 3=oscillate, 4=rotate. The arity and meaning of move_p1..p4 depend on the kind.
    float move_p1 = 0.f, move_p2 = 0.f, move_p3 = 0.f, move_p4 = 0.f; ///< movement parameters.
    std::vector<float> move_points; ///< Custom move (kind 5): flat `t,x,y` points (inline) and/or a file path.
    std::string        move_path;     ///< custom move file ("" = inline points).
    std::vector<TemporalComponentEdit> temporals; ///< Per-component temporal components (summed on the host into the layer amp). Always at least one entry; a layer with several `time` clauses keeps them all here.
    bool locked = false;  ///< prevent editing and dragging this component via the UI
    bool enabled = true;  ///< toggling off skips this component in preview and apply (without deleting)
    bool        use_expr = false; ///< Formula term: the profile is `expr` evaluated in x and y instead of an analytic shape (`expr "<formula>"`); amplitude and behaviour still apply, shape and movement are ignored.
    std::string expr;         ///< Formula text of a formula term; meaningful when `use_expr`.
    std::string load_path; ///< `load <file>`: a matrix file that replaces the analytic profile (amp and behaviour still apply, shape and movement are ignored); empty = analytic.
    bool is_noise_layer = false; ///< Noise layer: static noise applied before the envelope components. A component is either a spatial envelope layer or a noise layer; regular layers carry no noise.
    bool link_width = false, link_center = false, link_k0 = false; ///< Link toggles (Shape / Placement / Phase & momentum): when on, editing the primary field (Width X / Center X / k0_x) writes its partner too.
    NoiseState noise; ///< Per-component noise settings (meaningful only for noise layers)
};

/**
 * @brief Full envelope editor panel state.
 */
struct EnvelopeEditorPanel {
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    EnvelopeEditorPanel() = default;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    EnvelopeEditorPanel( const EnvelopeEditorPanel& ) = delete;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    EnvelopeEditorPanel& operator=( const EnvelopeEditorPanel& ) = delete;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    EnvelopeEditorPanel( EnvelopeEditorPanel&& ) noexcept = default;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     * @return [EnvelopeEditorPanel&] Reference to this panel.
     */
    EnvelopeEditorPanel& operator=( EnvelopeEditorPanel&& ) noexcept = default;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    ~EnvelopeEditorPanel() = default;

    int         panel_id = 0;      ///< stable unique panel id.
    bool        open     = true;   ///< whether the panel window is open.
    std::string title;             ///< ImGui window id: "<visible title>###enved_N" or "###moderef_N"; refreshed by EnvelopeEditorManager::refreshTitles().
    ImGuiID     saved_dock_id = 0; ///< last known dock node.

    int selected_target = 0; ///< index into the envelope registry

    int cache_after = 10; ///< `cache_after <n>`: steps of an unchanged moving profile before it is cached; 0 disables.
    int compute_mode_idx = 0; ///< Slot-level compute strategy: 0=auto, 1=cached, 2=device. Auto resolves to device when any component moves; an explicit override rides on Envelope::compute_mode.

    std::vector<SpatialComponentEdit> components; ///< the panel's spatial components.
    int selected_component = -1;                  ///< index of the selected component, or -1.

    bool sec_shape = true, sec_place = true, sec_phase = false,
         sec_behavior = false, sec_temporal = false, sec_movement = false; ///< Collapsible-section open state for the component editor. Shape and Placement default open, the rest closed. Persists across component switches, driven with ImGui::SetNextItemOpen plus a write-back.
    bool move_plot_open = false; ///< Movement section: trajectory plot expanded.

    PixelImage preview;                  ///< CPU-computed via Envelope::calculate
    bool       preview_dirty = true;     ///< whether the preview must be rebuilt.

    DisplayMode preview_mode     = DisplayMode::Abs2; ///< Preview display options (mirrors MatrixPanel)
    int         colormap_idx     = -1;                ///< -1 = auto.
    bool        use_manual_range = false;             ///< use manual_min/manual_max.
    double      manual_min = 0.0, manual_max = 1.0; ///< manual_min/manual_max = fixed colormap range.
    bool        log_scale = false; ///< log10 display transform.

    float zoom_scale = 1.f, pan_u = 0.f, pan_v = 0.f; ///< Zoom/pan (same logic as MatrixPanel) zoom_scale = image zoom, pan_u/pan_v = pan in logical UV space.

    /**
     * @brief Right-panel preview tab: Spatial = 0, Temporal = 1.
     */
    enum class PreviewTab { Spatial = 0, Temporal = 1 };
    PreviewTab active_preview_tab = PreviewTab::Spatial; ///< the selected tab.

    bool  preview_time_mode    = false; ///< Spatial preview evaluation. Static sums the raw spatial parts of every temporal group, all weight 1. Time mode multiplies each group by its temporal envelope at a preview time, which is the superposition the simulation actually drives.
    bool  preview_follow_sim   = true;  ///< time mode: use the current simulation t
    float preview_time         = 0.f;   ///< time mode: fixed preview time when not following

    bool temporal_show_superpos = true; ///< Temporal preview: curves per component plus the superposition.
    bool temporal_show_components = false; ///< Temporal preview: draw per-component curves even when a single component makes them identical to the superposition. With several components they are always drawn.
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
    float    drag_start_x = 0.f, drag_start_y = 0.f; ///< drag_start_x/y = centre at drag start, drag_start_wx/wy = widths at drag start.
    float    drag_start_wx = 0.f, drag_start_wy = 0.f; ///< Widths (width_x, width_y) of the dragged component at drag start.

    std::string last_apply_status; ///< last apply/preview status message.

    bool        reference_mode = false; ///< Reference-build mode, opened by the Mode window's "Build matrix…". When set, the panel offers "Save as mode reference…", which evaluates the panel's envelope to a standalone host grid and writes it into the workspace with no device target. The path is handed back through GuiContext::saved_mode_reference.
    std::string reference_name;         ///< default file stem for the saved reference

    bool live_apply        = false; ///< Every edit is committed at once (written to the matrix, or staged for the launch) without a revision. Off by default.
    bool live_apply_warned = false; ///< set after the user confirms the first-use warning

    bool        loaded       = false; ///< Whether the components were read from the slot envelope (and the matrix snapshot taken) at least once.
    std::string synced_text;          ///< Clause text of the slot envelope at the last load or commit; a different text with no staged edits triggers a reload.
    bool        staged       = false; ///< Edits not yet committed to the slot (Apply mode).
    bool        pending_edit = false; ///< An edit happened this frame and still has to be committed (Live) or staged (Apply); consumed by EnvelopeEditorManager::flushEdit().
    bool        was_focused  = false; ///< Focus state of the viewport window last frame; a gain of focus makes the panel the Sources target.

    /**
     * @brief Flags an edit of the components or the compute settings: the preview is rebuilt and the edit is committed or staged on the next flush.
     */
    void markEdited() {
        preview_dirty = true;
        pending_edit  = true;
    }

    std::vector<Type::complex> matrix_snapshot;                 ///< Matrix snapshot (current device data, loaded when no source envelope)
    bool                       matrix_snapshot_is_real = false; ///< whether the snapshot is real-valued.

    /**
     * @brief Revision history (one entry per Apply). The temporal state is stored
     * per-component inside SpatialComponentEdit.
     */
    struct Revision {
        std::string                       label; ///< "Rev N (t=X ps)"
        std::vector<SpatialComponentEdit> components; ///< the component state at this revision.
    };
    std::vector<Revision> revisions;        ///< revision history (one entry per Apply).
    int selected_revision = -1;             ///< selected revision index, or -1.
};

}

#endif
