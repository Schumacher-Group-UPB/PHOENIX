#pragma once

#ifdef SFML_RENDER

/**
 * @file property_spec.hpp
 * @brief Declarative layout of the Properties window: tab, section, sub-section, row.
 *
 * Every registry-driven rail tab is described here as data. A row is either a registry parameter (label,
 * unit, range, choices and flags come from its ParameterDescriptor) or a custom row, a named widget the
 * Properties window draws itself (system cards, grid pairs, boundary, channel table, ...). The spec holds
 * no ImGui types, so a unit test can enumerate it against the registry: every GUI-editable key must appear
 * in exactly one row, and the keys that are deliberately not offered are listed in hiddenKeys().
 */

#include <string>
#include <vector>

#include "gui/core/rail_tabs.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

/**
 * @brief The widgets a row can name instead of a single registry key.
 */
enum class CustomRow {
    None,           ///< A plain registry parameter row.
    SystemCards,    ///< System picker cards and the Load file button (`--system`).
    Workspace,      ///< Workspace folder field (`--path`).
    SystemParams,   ///< The active system's declared parameters of one SystemParamGroup (`arg`).
    GridPoints,     ///< Paired X/Y grid points (`--N`).
    GridSpacing,    ///< Paired dx/dy, a view over the staged points and size.
    GridSize,       ///< Paired X/Y system size (`--L`).
    Boundary,       ///< Per-axis boundary condition (`--boundary`).
    Zones,          ///< Refinement zone editor: zone list, auto generator, validation and summary (`--zone`).
    ZoneSubsteps,   ///< Read-only "Substeps per base step" of the staged zones; drawn only while zones are staged.
    InitRandom,     ///< Random initial state: switch, amplitude, distribution, correlation (`--initRandom`).
    EnvelopeHint,   ///< Pointer to the envelope editor and the Runstring.
    SolverScheme,   ///< Scheme, execution mode and adaptive step of the staged `--solver`.
    LaunchShape,    ///< Threads per block, subgrids, fused tile, batch and stencil of the staged `--solver`.
    DtSchedule,     ///< Summary of the dt schedule and the button opening its editor (`--dt-adaptive`).
    OutputFiles,    ///< File-output switch and the output phases (`--output`, `--historyMatrix`).
    ChannelTable,   ///< Processing channels: global cadence, per-channel cadence and `at` lists.
    FftFilter,      ///< FFT filter switch, interval and `once`.
    Backend,        ///< Backend cards (`--backend`).
    Device,         ///< Device selector (`--gpu`).
    LaunchBar,      ///< Validate and the report.
    RunFinished,    ///< Notice that the previous run finished.
    GridReset,      ///< Reset of the staged grid fields to the loaded configuration.
    StartPaused,    ///< "Start paused" switch of the next launch.
    LaunchPreview,  ///< "Launches: ..." line and launch warnings.
    ParamMode,      ///< Live / Staged choice of running-mode edits.
    StateProgress,  ///< Progress bar, t / t_max, dt and run state.
    Speed,          ///< Speed limit slider and the current rate.
    Statistics,     ///< Iterations, step cost, rates and ETA.
    SaveMatrices,   ///< "Save matrices now" action.
    Runstring,      ///< Editable runstring with its actions.
    Results,        ///< Retained result-panel memory readout.
};

/**
 * @brief Grouping of the active system's declared parameters inside the Physical parameters section.
 */
enum class SystemParamGroup : int {
    Rates,        ///< Rates and losses: parameters with a per-time unit.
    Interactions, ///< Interaction strengths: energy-area and rate-area units.
    Masses,       ///< Masses and constants: dimensionless or unit-less parameters.
};

constexpr int kSystemParamGroupCount = 3; ///< Number of SystemParamGroup values.

/**
 * @brief The group a declared system parameter is shown in.
 * @param[in] unit [const std::string&] Declared unit text, e.g. `ps^-1`, `eV*mum^2`; empty for none.
 * @return [SystemParamGroup] Interactions for energy or area-bearing units, Rates for any other unit, Masses for none.
 */
SystemParamGroup systemParamGroup( const std::string& unit );

/**
 * @brief Display label of a declared system parameter: Greek letters and subscripts the way the physics is written.
 * A `_` in a label is drawn as a subscript by the property row.
 * @param[in] name [const std::string&] Parameter name as declared by the system.
 * @return [std::string] The typeset label, or @p name when no mapping exists.
 */
std::string systemParamLabel( const std::string& name );

/**
 * @brief When a row is offered.
 */
enum class RowWhen {
    Always,      ///< Setup and running.
    SetupOnly,   ///< Only before a launch.
    RunningOnly, ///< Only while a run exists.
};

/**
 * @brief One row of a section.
 */
struct SpecRow {
    const char*              key    = nullptr;           ///< Registry key of a parameter row; null for a custom row.
    CustomRow                custom = CustomRow::None;   ///< Widget of a custom row.
    int                      arg    = 0;                 ///< Custom row argument (a SystemParamGroup for SystemParams).
    const char*              label  = nullptr;           ///< Row label for a custom row (also what the filter matches) and the placeholder label of a system row the active system lacks.
    const char*              unit   = nullptr;           ///< Placeholder unit of a system row the active system lacks.
    std::vector<const char*> covers = {};                ///< Registry keys a custom row edits.
    RowWhen                  when   = RowWhen::Always;   ///< When the row is offered.
    bool                     mirror = false;             ///< A second appearance of a widget drawn elsewhere; not counted for coverage.
    bool                     optional = false;           ///< Skip the row silently when the active system does not declare the key.
};

/**
 * @brief A flat sub-section of a section card: small-caps title over rows.
 */
struct SpecSub {
    const char*          id    = nullptr; ///< Stable id; null for the untitled rows at the top of a section.
    const char*          icon  = nullptr; ///< Icon of the title, or null.
    const char*          title = nullptr; ///< Title; null draws the rows without a header.
    std::vector<SpecRow> rows;            ///< Rows.
};

/**
 * @brief A collapsible section card.
 */
struct SpecSection {
    const char*          id              = nullptr; ///< Stable id of the card.
    const char*          icon            = nullptr; ///< Icon of the title.
    const char*          title           = nullptr; ///< Title.
    bool                 default_open    = true;    ///< Open state before the user toggles it.
    const char*          requires_system = nullptr; ///< Name of the only system the section applies to; other systems grey it out. Null for always.
    const char*          needs_hint      = nullptr; ///< Callout shown in a greyed section.
    RowWhen              when            = RowWhen::Always; ///< When the whole section is offered.
    std::vector<SpecSub> subs;                      ///< Sub-sections; the one without a title draws first.
};

/**
 * @brief The sections of one rail tab.
 */
struct SpecTab {
    RailTab                  tab;      ///< The rail tab.
    std::vector<SpecSection> sections; ///< Sections in display order.
};

/**
 * @brief A registry key the Properties window deliberately does not offer.
 */
struct HiddenKey {
    const char* key;    ///< Registry key.
    const char* reason; ///< Where it is edited instead, or why it is not a GUI setting.
};

/**
 * @brief The declarative spec of the registry-driven rail tabs (Run, System, Grid, Initial state, Time & solver, Output, Hardware).
 * @return [const std::vector<SpecTab>&] The tabs, built once.
 */
const std::vector<SpecTab>& propertySpec();

/**
 * @brief The spec of one rail tab.
 * @param[in] tab [RailTab] Tab to look up.
 * @return [const SpecTab*] The tab, or nullptr for tabs that are not registry-driven (Sources, Analysis, Data, Developer).
 */
const SpecTab* propertySpecFor( RailTab tab );

/**
 * @brief The registry keys that are GUI-editable but deliberately not offered as a row.
 * @return [const std::vector<HiddenKey>&] Keys with the reason each is hidden.
 */
const std::vector<HiddenKey>& hiddenKeys();

/**
 * @brief Whether a spec row names a registry key explicitly (as a parameter row), which keeps it out of the generic system-parameter groups.
 * @param[in] key [const char*] Registry key.
 * @return [bool] true when some row has exactly this key.
 */
bool specNamesKey( const char* key );

/**
 * @brief Whether the GUI can edit a registry key: it has a setter or is structural, and is neither a launch directive nor CPU-only.
 * @param[in] d [const ParameterDescriptor&] Descriptor to test.
 * @return [bool] true for keys that must be reachable from the spec or the hidden list.
 */
bool isGuiEditable( const ParameterDescriptor& d );

/**
 * @brief Result of comparing the spec with a registry.
 */
struct SpecAudit {
    std::vector<std::string> missing;    ///< GUI-editable keys that no row and no hidden entry covers.
    std::vector<std::string> duplicated; ///< Keys covered by more than one row, or both covered and hidden.
    std::vector<std::string> unknown;    ///< Keys named by the spec or the hidden list that the registry does not hold (system parameters named by optional rows excepted).
};

/**
 * @brief Compares the spec with a registry.
 * System-scoped keys count as covered when a row names them or when their unit places them in a SystemParamGroup (always true), so they never go missing.
 * @param[in] registry [const std::vector<ParameterDescriptor>&] The registry to audit, general and system descriptors.
 * @return [SpecAudit] Missing, duplicated and unknown keys; all empty when the spec is consistent.
 */
SpecAudit auditPropertySpec( const std::vector<ParameterDescriptor>& registry );

}

#endif
