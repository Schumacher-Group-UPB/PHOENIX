#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "cuda/typedef.cuh"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

// Wavefunction/reservoir snapshots taken at runtime, restorable from the
// Control window (or the S key).
class SnapshotManager {
   public:
    struct Snapshot {
        std::string label;
        double      time = 0.0;
        Type::host_vector<Type::complex> wf_plus, wf_minus;
        Type::host_vector<Type::complex> rv_plus, rv_minus;
    };

    std::vector<Snapshot> snapshots;
    int                   selected = -1;

    bool hasSelection() const { return selected >= 0 && selected < (int)snapshots.size(); }

    // Execute the requested snapshot actions against the solver matrices.
    void handle( Solver& solver, bool take, bool restore_snap, bool restore_initial, bool delete_snap );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
