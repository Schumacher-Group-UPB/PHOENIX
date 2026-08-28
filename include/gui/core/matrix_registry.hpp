#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

// One entry for every matrix the GUI can display.
struct MatrixDescriptor {
    std::string                label;
    DeviceMatrix<Type::complex>* complex_mat = nullptr;
    DeviceMatrix<Type::real>*    real_mat    = nullptr;
    bool                       is_phase    = false;
    bool                       available   = true; // false → greyed out / skipped

    bool isComplex() const { return complex_mat != nullptr; }
};

class MatrixRegistry {
   public:
    // Populate from all matrices the solver exposes (twin-mode and feature
    // dependent entries included but flagged unavailable where appropriate).
    void build( Solver& solver );

    // Null every device pointer and mark every row unavailable, KEEPING the
    // labels so panels and combos still have something to show.
    //
    // Must be called before the solver is destroyed. The descriptors point
    // straight at DeviceMatrix objects owned by Solver::matrix, and
    // PanelManager::update blits from whatever they point at every frame — a
    // dangling descriptor is a read of freed memory, not a blank panel.
    // Unused at this stage (the solver outlives the GUI); it exists for the
    // stop/relaunch path the next stage adds.
    void detach();

    int  count() const { return (int)items_.size(); }
    bool validIndex( int i ) const { return i >= 0 && i < count(); }

    const MatrixDescriptor& operator[]( int i ) const { return items_[i]; }

    auto begin() const { return items_.begin(); }
    auto end() const { return items_.end(); }

   private:
    std::vector<MatrixDescriptor> items_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
