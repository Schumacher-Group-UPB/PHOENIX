#pragma once

#ifdef SFML_RENDER

/**
 * @file matrix_registry.hpp
 * @brief GUI-side registry of the displayable device matrices.
 */

#include <cstddef>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

/**
 * @brief Type-erased read-only view of a matrix's host display mirror.
 * Exactly one of @ref cdata and @ref rdata is non-null for a populated view; both are null for an
 * empty one. The pointers alias DeviceMatrix::getDisplayData() and stay valid only while the
 * display lock is held and the owning solver lives.
 */
struct DisplayView {
    const Type::complex* cdata = nullptr; ///< display mirror of a complex matrix, or null
    const Type::real*    rdata = nullptr; ///< display mirror of a real matrix, or null
    std::size_t          size  = 0;       ///< element count of the mirror (0 for an empty view)

    /**
     * @brief Whether the view refers to a display mirror.
     * @return [bool] true when either data pointer is set.
     */
    explicit operator bool() const { return cdata != nullptr || rdata != nullptr; }

    /**
     * @brief Whether the view refers to a complex mirror.
     * @return [bool] true when @ref cdata is set.
     */
    bool isComplex() const { return cdata != nullptr; }
};

/**
 * @brief One entry for every matrix the GUI can display.
 *
 * Built from the active system document's declared matrix slots: `name` is the
 * declared name, `label` the display name, `group` the declared grouping tag and
 * `role` the declared MatrixRole as an int, which keeps this header free of the
 * system-document include. Device pointers are attached by build(Solver&).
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

    /**
     * @brief Whether this descriptor is backed by a complex device matrix.
     * @return [bool] True when the complex device matrix is bound.
     */
    bool isComplex() const { return complex_mat != nullptr; }

    /**
     * @brief Host display mirror of whichever device matrix backs this descriptor.
     * The complex matrix takes precedence, matching isComplex(). Callers must hold the display
     * lock (SolverControl::lockDisplay / displayLock) while reading through the result.
     * @return [DisplayView] The mirror, or an empty view when neither matrix is attached.
     */
    DisplayView displayView() const {
        if ( complex_mat ) {
            const auto& hd = complex_mat->getDisplayData();
            return { hd.data(), nullptr, hd.size() };
        }
        if ( real_mat ) {
            const auto& hd = real_mat->getDisplayData();
            return { nullptr, hd.data(), hd.size() };
        }
        return {};
    }
};

/**
 * @brief Owns the descriptors for every matrix the GUI can display.
 */
class MatrixRegistry {
   public:
    /**
     * @brief Populates from the active system document's declared matrix slots,
     * resolving each to its concrete device storage.
     *
     * Twin-mode and feature-dependent slots are included but flagged unavailable
     * where appropriate.
     * The synthesized `<slot>_amp` / `<slot>_amp_next` temporal amplitudes are 1-D
     * buffers rather than grid matrices, so they are excluded, as are slots that are
     * declared but unbound. Every grid slot is listed, including the unallocated
     * `& regen` noise field, which is flagged unavailable so the UI can grey it out.
     * @param[in,out] solver [Solver&] Solver whose system document and device storage are resolved.
     */
    void build( Solver& solver );

    /**
     * @brief Nulls every device pointer and marks every row unavailable, keeping the
     * labels so panels and combos still have something to show.
     * Labels survive so a panel bound to a matrix keeps its identity across a
     * stop/relaunch; only the storage-backed part goes away. Must be called before
     * the owning solver is destroyed.
     * @warning Must be called before the solver is destroyed. The descriptors point
     * straight at DeviceMatrix objects owned by Solver::matrix, and
     * PanelManager::update blits from whatever they point at every frame, so a
     * dangling descriptor reads freed memory rather than showing a blank panel. It
     * exists for the stop and relaunch path, where the solver dies while the GUI
     * keeps running.
     */
    void detach();

    /**
     * @brief Number of registered matrices.
     * @return [int] Number of descriptors.
     */
    int  count() const { return (int)items_.size(); }

    /**
     * @brief Whether @p i is a valid index.
     * @param[in] i [int] Index to test.
     * @return [bool] True when 0 <= @p i < count().
     */
    bool validIndex( int i ) const { return i >= 0 && i < count(); }

    /**
     * @brief Access the descriptor at @p i (validIndex must hold).
     * @param[in] i [int] Descriptor index, in [0, count()).
     * @return [const MatrixDescriptor&] Descriptor at @p i.
     */
    const MatrixDescriptor& operator[]( int i ) const { return items_[i]; }

    /**
     * @brief Iterator to the first descriptor.
     * @return [auto] Const iterator over the descriptors.
     */
    auto begin() const { return items_.begin(); }
    /**
     * @brief Iterator past the last descriptor.
     * @return [auto] Const end iterator over the descriptors.
     */
    auto end() const { return items_.end(); }

   private:
    std::vector<MatrixDescriptor> items_; ///< the registered descriptors.
};

}

#endif
