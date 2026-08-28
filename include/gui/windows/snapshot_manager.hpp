#pragma once

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX {
class Solver;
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

    // Storage mode for NEW snapshots (set from the Control window dropdown).
    SnapshotStorage storage_mode = SnapshotStorage::RAM;

    [[nodiscard]] bool hasSelection() const { return selected >= 0 && selected < (int)snapshots.size(); }

    // Individual snapshot actions (each replaces one flag of the old
    // four-bool handle()). All must be called with the solver parked.
    // reset_flags = SystemParameters::ResetFlag bitmask controlling whether a
    // restore also rebuilds parameters (ResetParams) and envelopes (ResetEnvelopes).
    void take( Solver& solver );
    void removeSelected( Solver& solver );
    void restoreSelected( Solver& solver, int reset_flags );
    void restoreInitial( Solver& solver, int reset_flags );

    // For a disk-backed snapshot: load its host vectors from disk into the
    // snapshot's RAM fields (used before restore). No-op for RAM snapshots.
    void loadToRam( Solver& solver, Snapshot& s );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
