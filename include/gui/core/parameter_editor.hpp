#pragma once

#ifdef SFML_RENDER

/**
 * @file parameter_editor.hpp
 * @brief The one apply path of registry edits: direct writes before a launch, live commits or staged edits while running.
 */

#include <map>
#include <string>

#include "gui/core/saved_defaults.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Routes every Properties edit of a registry parameter to the staged configuration, the live solver or a staging buffer.
 *
 * Before a launch (Setup) an edit is written straight through the descriptor setter, because the next launch
 * is built from it. While a run exists a runtime-updatable edit is committed to the solver immediately
 * (live mode) or held in the staging buffer until Apply (staged mode); the Properties window shows held edits
 * with the amber dot and the Apply / Discard bar. Every committed running edit lands on the change timeline.
 * Parameters that cannot change while running are never routed here: their rows are Locked.
 */
class ParameterEditor {
   public:
    bool live = true; ///< Whether running-mode edits apply at once (true) or are staged until Apply (false).

    /**
     * @brief Captures the current values as the "Revert to default" baseline.
     * @param[in,out] sys [SystemParameters&] Parameters whose runtime-editable values are captured.
     * @note Called when a session starts; revertToDefaults() captures lazily if this was never called.
     */
    void initDefaults( SystemParameters& sys ) { captureDefaults( sys ); }

    /**
     * @brief Routes an edit: write it (Setup), apply it live, or stage it.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters, solver and edit context.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the edited parameter.
     * @param[in] v [const ParamValue&] New value.
     * @param[in] coalesce [bool] true while a continuous gesture (a drag) is in progress, so the timeline records one event.
     */
    void propose( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v, bool coalesce = false );

    /**
     * @brief Routes the restore of a cancelled drag so that it nets to no change.
     * Called whenever the drag was cancelled, also when the value already equals the press value.
     * Setup: the press value is written. Live: the press value is committed unless it is already applied,
     * and the drag's coalesced timeline event is dropped instead of being overwritten. Staged: the staged
     * entry is set back to the press value, or removed when that equals the applied value.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters, solver, edit context and timeline.
     * @param[in] d [const ParameterDescriptor&] Descriptor of the edited parameter.
     * @param[in] v [const ParamValue&] Value at the press of the cancelled drag.
     */
    void cancel( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v );

    /**
     * @brief Applies one value to the staged configuration (Setup) or the live solver (running).
     * Setup simply writes the value. While running, the solver is paused around the write, dirty marking is
     * debounced so a drag collapses into one re-bake, the RNG engine switch rebuilds the device RNG from the
     * current seed, clearing the noise clears its buffer, and an edit that changes a guard re-evaluates the
     * guard map and rebuilds the GUI registries in lockstep. A restart-required key is refused with a
     * notification, since no running solver can take it.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters, solver, registries and timeline.
     * @param[in] d [const ParameterDescriptor&] Descriptor being applied.
     * @param[in] v [const ParamValue&] Value to apply.
     * @param[in] coalesce [bool] true while a continuous gesture is in progress.
     */
    void commit( GuiContext& ctx, const ParameterDescriptor& d, const ParamValue& v, bool coalesce = false );

    /**
     * @brief The staged value of a parameter.
     * @param[in] d [const ParameterDescriptor&] Descriptor to look up.
     * @return [const ParamValue*] The held value, or nullptr when none is staged.
     */
    const ParamValue* staged( const ParameterDescriptor& d ) const;

    /**
     * @brief Number of staged edits.
     * @return [int] Count.
     */
    int stagedCount() const { return static_cast<int>( pending_.size() ); }

    /**
     * @brief Commits every staged edit in registry order and clears the buffer.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters and solver.
     */
    void applyStaged( GuiContext& ctx );

    /**
     * @brief Drops every staged edit.
     */
    void discardStaged() { pending_.clear(); }

    /**
     * @brief Drops the staged edit of one parameter.
     * @param[in] d [const ParameterDescriptor&] Descriptor whose edit is dropped.
     */
    void discardStaged( const ParameterDescriptor& d ) { pending_.erase( keyOf( d ) ); }

    /**
     * @brief Reverts one parameter: drops its staged edit, or when none is staged restores the captured baseline value.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters and solver.
     * @param[in] d [const ParameterDescriptor&] Descriptor to revert.
     * @return [bool] true when something was reverted (a staged edit existed, or the value differed from the baseline).
     */
    bool revert( GuiContext& ctx, const ParameterDescriptor& d );

    /**
     * @brief Whether a parameter can be reverted: it has a staged edit, or its live value differs from the captured baseline.
     * @param[in,out] sys [SystemParameters&] Parameters to read.
     * @param[in] d [const ParameterDescriptor&] Descriptor to test.
     * @return [bool] true when revert() would change something.
     */
    bool canRevert( SystemParameters& sys, const ParameterDescriptor& d ) const;

    /**
     * @brief Captures the current values of every settable parameter (runtime-editable or launch-only) as the baseline of revert() and revertToDefaults().
     * @param[in,out] sys [SystemParameters&] Parameters to read.
     */
    void captureDefaults( SystemParameters& sys );

    /**
     * @brief Restores every runtime-editable, live-applicable parameter to the captured baseline and clears the staging buffer.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the parameters and solver.
     */
    void revertToDefaults( GuiContext& ctx );

   private:
    /**
     * @brief Stable key of a descriptor in the staging and default maps.
     * @param[in] d [const ParameterDescriptor&] Descriptor to key.
     * @return [std::string] The CLI key, or the display name when there is none.
     */
    static std::string keyOf( const ParameterDescriptor& d );

    std::map<std::string, ParamValue> pending_;        ///< Edits held while running in staged mode, keyed by keyOf().
    SavedDefaults                     saved_defaults_; ///< Baseline of revert() and revertToDefaults().
};

}

#endif
