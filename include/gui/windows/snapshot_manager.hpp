#pragma once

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

// Where a snapshot's wavefunction/reservoir data is stored.
enum class SnapshotStorage {
    RAM,  // host vectors in memory (fast restore)
    Disk, // files under <outputPath>/snapshots/ (async save)
    Both, // RAM copy + async disk write
};

// Wavefunction/reservoir snapshots taken at runtime, restorable from the
// Control window (or the S key). Captures the FULL simulation state so a
// restore can reconstruct envelopes + parameters + matrices as they were.
// Matrix data is ALWAYS kept host-side (RAM host_vector or disk files).
class SnapshotManager {
   public:
    struct Snapshot {
        std::string label;
        double      time = 0.0;
        SnapshotStorage storage = SnapshotStorage::RAM;

        // Grid the snapshot was taken on. A snapshot outlives its run now (the
        // GUI can stop and relaunch with a different --N), so the host vectors
        // below are only meaningful against a grid of exactly this shape — a
        // restore into a differently sized grid is refused, not resized.
        Type::uint32 N_c = 0, N_r = 0;

        // RAM-backed wavefunction/reservoir (empty for pure disk snapshots).
        Type::host_vector<Type::complex> wf_plus, wf_minus;
        Type::host_vector<Type::complex> rv_plus, rv_minus;

        // Disk file paths (empty for pure RAM snapshots).
        std::string path_wf_plus, path_wf_minus;
        std::string path_rv_plus, path_rv_minus;

        // Full-state capture: envelope runstrings (keyed by CLI key: "pulse",
        // "pump", ...) and the kernel parameters at capture time. Restoring
        // rebuilds envelopes + matrices so the pulse/pump/potential layout
        // matches the snapshot, not just the wavefunction.
        std::map<std::string, std::string> envelopes;
        SystemParameters::KernelParameters params;
    };

    std::vector<Snapshot> snapshots;
    int                   selected = -1;

    // Host-RAM storage cap (D-A2-15): taking a snapshot beyond this many drops
    // the oldest (auto-trim) and notifies. Clamped to >= 1 at the take() site.
    int max_snapshots = 8;

    // Storage mode for NEW snapshots (set from the Control window dropdown).
    SnapshotStorage storage_mode = SnapshotStorage::RAM;

    [[nodiscard]] bool hasSelection() const { return selected >= 0 && selected < (int)snapshots.size(); }

    // Total host RAM held by ALL snapshots' wavefunction/reservoir vectors
    // (bytes). Used for the memory readout in snapshots_window.
    [[nodiscard]] std::size_t storedBytes() const;

    // Individual snapshot actions (each replaces one flag of the old
    // four-bool handle()). All must be called with the solver parked.
    // reset_flags = SystemParameters::ResetFlag bitmask controlling whether a
    // restore also rebuilds parameters (ResetParams) and envelopes (ResetEnvelopes).
    void take( Solver& solver );
    void removeSelected( Solver& solver );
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

    // For a disk-backed snapshot: load its host vectors from disk into the
    // snapshot's RAM fields (used before restore). No-op for RAM snapshots.
    void loadToRam( Solver& solver, Snapshot& s );

    // Build a Snapshot holding a consistent HOST copy of the live solver state
    // (wavefunctions/reservoir only) WITHOUT adding it to the list and WITHOUT
    // envelopes/params — a read-only probe for the comparison tool (step 5).
    // Must be called with the solver parked (ScopedSolverPause at the call
    // site); it touches device state and must not race the solver thread.
    Snapshot captureLive( Solver& solver );
};

// .phoenix <-> live snapshot conversions (A2 subplan 03). The live snapshot and
// the project's PhoenixSnapshot differ only in how the matrices are carried
// (Snapshots split per-part wavefunction/reservoir host vectors; PhoenixSnapshot
// carries a generic PhoenixMatrix list). KernelParameters travels as opaque
// params_json, serialised through ParameterRegistry so the two can never drift.
PhoenixSnapshot toPhoenixSnapshot( const SnapshotManager::Snapshot& s );
SnapshotManager::Snapshot fromPhoenixSnapshot( const PhoenixSnapshot& s );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
