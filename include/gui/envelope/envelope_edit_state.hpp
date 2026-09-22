#pragma once

#ifdef SFML_RENDER

#include <cstdint>
#include <string>
#include <vector>
#include "imgui.h"
#include "core/types.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

// Single temporal component editing state. A spatial layer (component) may
// carry several of these; they are summed on the host into the layer's amp
// (C1 subplan 20 / D-C1-50).
struct TemporalComponentEdit {
    int   type_idx = 0; // 0=constant, 1=gauss, 2=iexp, 3=cos
    float t0 = 0.f, sigma = 1.f, freq = 0.f;
};

// Noise settings for a NOISE-LAYER component. A component is EITHER a spatial
// envelope layer OR a noise layer — never both — so there is no `enabled` flag
// here: `SpatialComponentEdit::is_noise_layer` is the single source of truth
// (the old per-component "Add noise" overlay was removed).
struct NoiseState {
    float    amplitude          = 0.1f;
    int      type_idx           = 0;    // 0=Uniform, 1=Gaussian, 2=Correlated
    float    correlation_length = 1.0f; // same units as L_x / L_y
    int      seed               = 0;    // 0 = new random each rebuild
    uint32_t last_used_seed     = 0;    // stored after each preview; apply reuses it
};

// Per-component spatial editing state.
struct SpatialComponentEdit {
    float amp = 1.f, width_x = 1.f, width_y = 1.f;
    float x = 0.f, y = 0.f, exponent = 1.f;
    float k0_x = 0.f, k0_y = 0.f;
    int   m = 0; // topological charge (0 = none)
    // Type flags
    bool flag_gauss    = true;
    bool flag_ring     = false;
    bool flag_noDivide = true;
    bool flag_outerExp = false;
    bool flag_local    = false;
    // 0=plus, 1=minus, 2=both
    int polarization_idx = 2;
    // 0=add, 1=multiply, 2=replace, 3=adaptive, 4=complex
    int behavior_idx = 0;
    // Pseudo-adaptive timestep: 0=none, 1=auto, 2=value
    int   ads_idx   = 0;
    float ads_value = 0.0f;
    // Per-component temporal components (summed on the host into the layer amp).
    // Always at least one entry; a layer with several `time` clauses keeps them
    // all here (C1 subplan 20).
    std::vector<TemporalComponentEdit> temporals;
    // Lock: prevent editing and dragging this component via the UI
    bool locked = false;
    // Enable: toggling off skips this component in preview and apply (without deleting)
    bool enabled = true;
    // Noise layer: static noise applied first (before envelope components).
    // A component is EITHER a spatial envelope layer OR a noise layer; there is
    // no noise on top of a regular layer any more.
    bool is_noise_layer = false;
    // Link toggles (Shape / Placement / Phase & momentum): when on, editing the
    // primary field (Width X / Center X / k0_x) writes its partner too.
    bool link_width = false, link_center = false, link_k0 = false;
    // Per-component noise settings (meaningful only for noise layers)
    NoiseState noise;
};

// Full envelope editor panel state.
struct EnvelopeEditorPanel {
    // Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
    EnvelopeEditorPanel() = default;
    EnvelopeEditorPanel( const EnvelopeEditorPanel& ) = delete;
    EnvelopeEditorPanel& operator=( const EnvelopeEditorPanel& ) = delete;
    EnvelopeEditorPanel( EnvelopeEditorPanel&& ) noexcept = default;
    EnvelopeEditorPanel& operator=( EnvelopeEditorPanel&& ) noexcept = default;
    ~EnvelopeEditorPanel() = default;

    int         panel_id = 0;
    bool        open     = true;
    std::string title;
    ImGuiID     saved_dock_id = 0;

    int selected_target = 0; // index into the envelope registry

    std::vector<SpatialComponentEdit> components;
    int selected_component = -1;

    // Collapsible-section open state for the component editor. Shape and
    // Placement default open; the rest closed. Persists across component
    // switches (driven with ImGui::SetNextItemOpen + write-back).
    bool sec_shape = true, sec_place = true, sec_phase = false,
         sec_behavior = false, sec_temporal = false;

    // Preview image (CPU-computed via Envelope::calculate)
    PixelImage preview;
    bool       preview_dirty = true;

    // Preview display options (mirrors MatrixPanel)
    DisplayMode preview_mode     = DisplayMode::Abs2;
    int         colormap_idx     = -1;
    bool        use_manual_range = false;
    double      manual_min = 0.0, manual_max = 1.0;
    bool        log_scale = false;

    // Zoom/pan (same logic as MatrixPanel)
    float zoom_scale = 1.f, pan_u = 0.f, pan_v = 0.f;
    bool  square_aspect = false; // letterbox so grid pixels appear square

    // ---- Right-panel preview tab ----
    enum class PreviewTab { Spatial = 0, Temporal = 1 };
    PreviewTab active_preview_tab = PreviewTab::Spatial;

    // ---- Spatial preview evaluation ----
    // Static: sum of the raw spatial parts of every temporal group (all groups
    // weight 1). Time: each group is multiplied by its temporal envelope at a
    // preview time, i.e. the superposition the simulation actually drives.
    bool  preview_time_mode    = false; // false = static sum, true = time-weighted
    bool  preview_follow_sim   = true;  // time mode: use the current simulation t
    float preview_time         = 0.f;   // time mode: fixed preview time when not following

    // ---- Temporal preview ----
    // Curves are plotted per component AND as a superposition (complex sum of
    // the components' temporal envelopes).
    bool temporal_show_superpos = true;
    // Temporal preview time-range controls
    bool  temporal_auto_range = true;
    float temporal_t_lo = 0.f;
    float temporal_t_hi = 10.f;
    // Temporal preview curve visibility toggles
    bool temporal_show_abs = true;
    bool temporal_show_re  = true;
    bool temporal_show_im  = true;
    // Number of sample points per curve in the temporal preview
    int temporal_n_steps = 200;

    // Interactive drag state
    enum class DragMode { None, Move, ResizeX, ResizeY };
    DragMode drag_mode        = DragMode::None;
    int      drag_component   = -1;
    ImVec2   drag_start_mouse = {};
    float    drag_start_x = 0.f, drag_start_y = 0.f;
    float    drag_start_wx = 0.f, drag_start_wy = 0.f;

    std::string last_apply_status;

    // Live apply - every preview rebuild is immediately pushed to the GPU matrix
    bool live_apply        = false;
    bool live_apply_warned = false; // set after the user confirms the first-use warning

    // ---- Matrix snapshot (current device data, loaded when no source envelope) ----
    std::vector<Type::complex> matrix_snapshot;
    bool                       matrix_snapshot_is_real = false;

    // ---- Revision history (one entry per Apply) ----
    // temporal is stored per-component inside SpatialComponentEdit.
    struct Revision {
        std::string                       label; // "Rev N  (t=X ps)"
        std::vector<SpatialComponentEdit> components;
    };
    std::vector<Revision> revisions;
    int selected_revision = -1;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
