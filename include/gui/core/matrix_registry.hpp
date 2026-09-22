#pragma once

#ifdef SFML_RENDER

/**
 * @file matrix_registry.hpp
 * @brief GUI-side registry of the displayable device matrices.
 */

#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

/**
 * @brief One entry for every matrix the GUI can display. Built from the active system
 * document's declared matrix slots: `name` is the declared name, `label` the
 * display name, `group` the declared grouping tag (empty when none) and `role`
 * the declared MatrixRole (as an int, to keep this header free of the
 * system-document include). Device pointers are attached by build(Solver&).
 */
struct MatrixDescriptor {
    std::string                name;              ///< declared matrix name
    std::string                label;             ///< display label (derived from name)
    std::string                group;             ///< declared group tag ("" when none)
    int                        role       = 0;    ///< System::MatrixRole as int
    DeviceMatrix<Type::complex>* complex_mat = nullptr; ///< complex device storage, or null
    DeviceMatrix<Type::real>*    real_mat    = nullptr; ///< real device storage, or null
    bool                       is_phase    = false;     ///< whether the matrix is a phase quantity
    bool                       available   = true;      ///< false → greyed out / skipped

    /** @brief Whether this descriptor is backed by a complex device matrix. */
    bool isComplex() const { return complex_mat != nullptr; }
};

/** @brief Owns the descriptors for every matrix the GUI can display. */
class MatrixRegistry {
   public:
    /**
     * @brief Populate from the active system document's declared matrix slots, resolving
     * each slot to its concrete device storage (twin-mode and feature-dependent
     * slots included but flagged unavailable where appropriate).
     */
    void build( Solver& solver );

    /**
     * @brief Null every device pointer and mark every row unavailable, KEEPING the
     * labels so panels and combos still have something to show.
     *
     * Must be called before the solver is destroyed. The descriptors point
     * straight at DeviceMatrix objects owned by Solver::matrix, and
     * PanelManager::update blits from whatever they point at every frame — a
     * dangling descriptor is a read of freed memory, not a blank panel. Exists
     * for the stop/relaunch path, where the solver is destroyed while the GUI
     * keeps running.
     */
    void detach();

    /** @brief Number of registered matrices. */
    int  count() const { return (int)items_.size(); }

    /** @brief Whether @p i is a valid index. */
    bool validIndex( int i ) const { return i >= 0 && i < count(); }

    /** @brief Access the descriptor at @p i (validIndex must hold). */
    const MatrixDescriptor& operator[]( int i ) const { return items_[i]; }

    /** @brief Iterator to the first descriptor. */
    auto begin() const { return items_.begin(); }
    /** @brief Iterator past the last descriptor. */
    auto end() const { return items_.end(); }

   private:
    std::vector<MatrixDescriptor> items_; ///< the registered descriptors.
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
