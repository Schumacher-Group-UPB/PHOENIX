#pragma once

/**
 * @file snapshot_manager.hpp
 * @brief Runtime wavefunction/reservoir snapshots and the full-state restore path.
 */

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {
class Solver;
struct PhoenixSnapshot;
}

namespace PHOENIX::Gui {

/** @brief Where a snapshot's wavefunction/reservoir data is stored. */
enum class SnapshotStorage {
    RAM,  ///< host vectors in memory (fast restore)
    Disk, ///< files under <outputPath>/snapshots/ (async save)
    Both, ///< RAM copy + async disk write
};

/**
 * @brief Wavefunction/reservoir snapshots taken at runtime, restorable from the
 *        Control window (or the S key).
 *
 * Captures the FULL simulation state so a restore can reconstruct envelopes +
 * parameters + matrices as they were. Matrix data is ALWAYS kept host-side (RAM
 * host_vector or disk files).
 */
class SnapshotManager {
   public:
    /** @brief One captured full simulation state. */
    struct Snapshot {
        std::string label;                        ///< user-facing label
        double      time = 0.0;                   ///< simulation time at capture
        SnapshotStorage storage = SnapshotStorage::RAM; ///< where the data lives

        /**
         * @brief Grid the snapshot was taken on.
         *
         * A snapshot outlives its run (the GUI can stop and relaunch with a
         * different --N), so the host vectors below are only meaningful against
         * a grid of exactly this shape — a restore into a differently sized grid
         * is refused, not resized.
         */
        Type::uint32 N_c = 0, N_r = 0;

        /**
         * @brief RAM-backed state data, keyed by declared state-component name
         * (empty for pure disk snapshots). Arbitrary component count.
         */
        std::map<std::string, Type::host_vector<Type::complex>> states;

        /** @brief Disk file paths, keyed by declared state-component name. */
        std::map<std::string, std::string> state_paths;

        /** @return the state vector for `name`, or nullptr when absent. */
        const Type::host_vector<Type::complex>* state( const std::string& name ) const {
            const auto it = states.find( name );
            return it == states.end() || it->second.empty() ? nullptr : &it->second;
        }

        /**
         * @brief Full-state capture: envelope runstrings (keyed by CLI key:
         *        "pulse", "pump", ...) and the kernel parameters at capture time.
         *
         * Restoring rebuilds envelopes + matrices so the pulse/pump/potential
         * layout matches the snapshot, not just the wavefunction.
         */
        std::map<std::string, std::string> envelopes;
        SystemParameters::KernelParameters params; ///< kernel parameters at capture time

        /**
         * @brief The declared (non-derived) system parameters at capture time,
         *        keyed by declaration name (the snapshot JSON key).
         */
        std::map<std::string, ParamValue> system_values;
    };

    std::vector<Snapshot> snapshots; ///< all captured snapshots
    int                   selected = -1; ///< index of the selected snapshot, or -1

    /**
     * @brief Host-RAM storage cap: taking a snapshot beyond this many drops the
     *        oldest (auto-trim) and notifies. Clamped to >= 1 at the take() site.
     */
    int max_snapshots = 8;

    /** @brief Storage mode for NEW snapshots (set from the Control window dropdown). */
    SnapshotStorage storage_mode = SnapshotStorage::RAM;

    /** @brief Whether a valid snapshot is selected. */
    [[nodiscard]] bool hasSelection() const { return selected >= 0 && selected < (int)snapshots.size(); }

    /**
     * @brief Total host RAM held by ALL snapshots' wavefunction/reservoir
     *        vectors (bytes).
     *
     * Used for the memory readout in snapshots_window.
     */
    [[nodiscard]] std::size_t storedBytes() const;

    /**
     * @brief Take a snapshot of the current solver state.
     *
     * Must be called with the solver parked.
     */
    void take( Solver& solver );
    /** @brief Remove the selected snapshot. Must be called with the solver parked. */
    void removeSelected( Solver& solver );
    /**
     * @brief Restore the selected snapshot.
     *
     * @p reset_flags is a SystemParameters::ResetFlag bitmask controlling whether
     * a restore also rebuilds parameters (ResetParams) and envelopes
     * (ResetEnvelopes). Must be called with the solver parked.
     */
    void restoreSelected( Solver& solver, int reset_flags );

    /**
     * @brief Reset the run to its initial state, touching exactly the parts named
     *        by @p reset_flags (see SystemParameters::ResetFlag).
     *
     * Contract (see the truth table in snapshot_manager.cpp):
     * - ResetMatrices  restores wavefunction/reservoir (current + buffers) from the
     *   initial_state_* / initial_reservoir_* sources and zeros the RK / FFT
     *   scratch; pump/pulse/potential/fft_mask are left untouched.
     * - ResetParams    restores kernel_parameters from the startup snapshot.
     * - ResetEnvelopes rebuilds pump/pulse/potential/fft_mask matrices (and
     *   refreshes the initial-state host buffers) from the startup definitions.
     * - Any flag resets t to 0 and flags the plan for re-record.
     *
     * Must be called with the solver parked (ScopedSolverPause at the call site);
     * this function also touches device state and must not race the solver thread.
     */
    void restoreInitial( Solver& solver, int reset_flags );

    /**
     * @brief For a disk-backed snapshot: load its host vectors from disk into
     *        the snapshot's RAM fields (used before restore).
     *
     * No-op for RAM snapshots.
     */
    void loadToRam( Solver& solver, Snapshot& s );

    /**
     * @brief Build a Snapshot holding a consistent HOST copy of the live solver
     *        state (wavefunctions/reservoir only).
     *
     * Without adding it to the list and without envelopes/params — a read-only
     * probe for the comparison tool. Must be called with the solver parked
     * (ScopedSolverPause at the call site); it touches device state and must not
     * race the solver thread.
     */
    Snapshot captureLive( Solver& solver );
};

/**
 * @brief Convert a live snapshot to the project's `.phoenix` representation.
 *
 * The live snapshot and the project's PhoenixSnapshot differ only in how the
 * matrices are carried (Snapshots split per-part wavefunction/reservoir host
 * vectors; PhoenixSnapshot carries a generic PhoenixMatrix list). KernelParameters
 * travels as opaque params_json, serialised through ParameterRegistry so the two
 * can never drift.
 */
PhoenixSnapshot toPhoenixSnapshot( const SnapshotManager::Snapshot& s );
/**
 * @brief Convert a `.phoenix` snapshot back to a live snapshot.
 * @see toPhoenixSnapshot for the representation difference.
 */
SnapshotManager::Snapshot fromPhoenixSnapshot( const PhoenixSnapshot& s );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
