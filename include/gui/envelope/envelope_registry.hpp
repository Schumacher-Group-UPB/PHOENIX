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

/** @brief Registry entry for a matrix slot the envelope editor can target. */
struct EnvelopeDescriptor {
    std::string                label;                      ///< display label.
    Envelope*                  source_env   = nullptr;      ///< the envelope this target edits, or null.
    DeviceMatrix<Type::real>*    real_target  = nullptr; ///< pump+/-, potential+/-
    DeviceMatrix<Type::complex>* cmplx_target = nullptr; ///< pulse+/-, psi+/-, n+/-
    Type::host_vector<Type::complex>* host_target = nullptr; ///< initial_state+/- (host only)
    bool                       is_complex   = false;       ///< whether the target is complex-valued.
    Envelope::Polarization     polarization = Envelope::Polarization::Plus; ///< plus/minus component.
    bool                       available    = true;        ///< false when the target is not present.
    std::string                unavail_reason;             ///< why the target is unavailable ("" when available).
};

/** @brief Owns the envelope-editor target descriptors. */
class EnvelopeRegistry {
   public:
    /**
     * @brief The parameter-only half: the row set, its labels, polarizations,
     * complexity and source envelopes, with every device/host target left null.
     * Everything here is derivable from SystemParameters alone, so it is valid
     * with no solver, which lets the user stage envelope edits before a solver
     * exists.
     */
    void buildFromSystem( SystemParameters& system );

    /**
     * @brief Populate from all targetable matrices the solver exposes. Plus and
     * minus polarizations come from one shared row table. Calls
     * buildFromSystem() first, then fills in the device/host targets, so the
     * two paths can never disagree on the row set.
     */
    void build( Solver& solver );

    /** @brief Number of registered targets. */
    int  count() const { return (int)items_.size(); }

    /** @brief Whether @p i is a valid index. */
    bool validIndex( int i ) const { return i >= 0 && i < count(); }

    /** @brief Access the descriptor at @p i (validIndex must hold). */
    EnvelopeDescriptor&       operator[]( int i ) { return items_[i]; }

    /** @brief Access the descriptor at @p i (validIndex must hold). */
    const EnvelopeDescriptor& operator[]( int i ) const { return items_[i]; }

    /**
     * @brief First available entry, or -1 when none are available (guarded by
     * validIndex at the call sites).
     */
    int firstAvailable() const;

   private:
    std::vector<EnvelopeDescriptor> items_; ///< the registered targets.
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
