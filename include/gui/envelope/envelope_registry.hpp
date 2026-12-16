#pragma once

#ifdef SFML_RENDER

/**
 * @file envelope_registry.hpp
 * @brief Registry of matrix slots the envelope editor can target.
 */

#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"
#include "system/envelope.hpp"

namespace PHOENIX {
class Solver;
class SystemParameters;
}

namespace PHOENIX::Gui {

/**
 * @brief Registry entry for a matrix slot the envelope editor can target.
 */
struct EnvelopeDescriptor {
    std::string                label;                      ///< display label.
    Envelope*                  source_env   = nullptr;      ///< the envelope this target edits, or null.
    DeviceMatrix<Type::real>*    real_target  = nullptr; ///< pump+/-, potential+/-
    DeviceMatrix<Type::complex>* cmplx_target = nullptr; ///< pulse+/-, psi+/-, n+/-
    Type::host_vector<Type::complex>* host_target = nullptr; ///< initial_state+/- (host only)
    bool                       is_complex   = false;       ///< whether the target is complex-valued.
    bool                       available    = true;        ///< false when the target is not present.
    std::string                unavail_reason;             ///< why the target is unavailable ("" when available).
};

/**
 * @brief Owns the envelope-editor target descriptors.
 */
class EnvelopeRegistry {
   public:
    /**
     * @brief The parameter-only half: the row set, its labels, polarizations,
     * complexity and source envelopes, with every device and host target left null.
     *
     * Everything is derivable from SystemParameters alone, so it is valid with no
     * solver, which lets the user stage envelope edits before a solver exists.
     * One row per `& envelope` matrix with no target or polarization expansion. The
     * targets are device- and solver-owned, so this half stays valid without a
     * solver and lets the user stage edits before one exists.
     * @param[in,out] system [SystemParameters&] Parameters the rows are derived from.
     */
    void buildFromSystem( SystemParameters& system );

    /**
     * @brief Populates from all targetable matrices the solver exposes.
     *
     * Plus and minus polarizations come from one shared row table. Calls
     * buildFromSystem() first and then fills in the device and host targets, so the
     * two paths can never disagree on the row set.
     * Runs buildFromSystem() first and then walks the slots in the same order, so
     * the two passes cannot disagree on the row set. An unbound slot is looked up
     * among the state components' host initial vectors, which is where an
     * initial-condition envelope's storage lives.
     * @param[in,out] solver [Solver&] Solver whose targetable matrices are registered.
     */
    void build( Solver& solver );

    /**
     * @brief Number of registered targets.
     * @return [int] Number of registered targets.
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
     * @return [EnvelopeDescriptor&] Mutable descriptor at @p i.
     */
    EnvelopeDescriptor&       operator[]( int i ) { return items_[i]; }

    /**
     * @brief Access the descriptor at @p i (validIndex must hold).
     * @param[in] i [int] Descriptor index, in [0, count()).
     * @return [const EnvelopeDescriptor&] Descriptor at @p i.
     */
    const EnvelopeDescriptor& operator[]( int i ) const { return items_[i]; }

    /**
     * @brief First available entry, or -1 when none are available (guarded by
     * validIndex at the call sites).
     * @return [int] Index of the first available entry, or -1 when none.
     */
    int firstAvailable() const;

   private:
    std::vector<EnvelopeDescriptor> items_; ///< the registered targets.
};

}

#endif
