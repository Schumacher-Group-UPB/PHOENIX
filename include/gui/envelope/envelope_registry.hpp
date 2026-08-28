#pragma once

#ifdef SFML_RENDER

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

// Registry entry for a matrix slot the envelope editor can target.
struct EnvelopeDescriptor {
    std::string                label;
    Envelope*                  source_env   = nullptr;
    DeviceMatrix<Type::real>*    real_target  = nullptr; // pump+/-, potential+/-
    DeviceMatrix<Type::complex>* cmplx_target = nullptr; // pulse+/-, psi+/-, n+/-
    Type::host_vector<Type::complex>* host_target = nullptr; // initial_state+/- (host only)
    bool                       is_complex   = false;
    Envelope::Polarization     polarization = Envelope::Polarization::Plus;
    bool                       available    = true;
    std::string                unavail_reason;
};

class EnvelopeRegistry {
   public:
    // The parameter-only half: the row set, its labels, polarizations,
    // complexity and source envelopes, with every device/host target left null.
    // Everything here is derivable from SystemParameters alone, so it is valid
    // with no solver — which is what a future setup workspace needs in order to
    // let the user stage envelope edits before a solver exists.
    // Not called on its own yet; build() below is its only caller today.
    void buildFromSystem( SystemParameters& system );

    // Populate from all targetable matrices the solver exposes. Plus and
    // minus polarizations come from one shared row table. Calls
    // buildFromSystem() first, then fills in the device/host targets, so the
    // two paths can never disagree on the row set.
    void build( Solver& solver );

    int  count() const { return (int)items_.size(); }
    bool validIndex( int i ) const { return i >= 0 && i < count(); }

    EnvelopeDescriptor&       operator[]( int i ) { return items_[i]; }
    const EnvelopeDescriptor& operator[]( int i ) const { return items_[i]; }

    // First available entry, or -1 when none are available (guarded by
    // validIndex at the call sites).
    int firstAvailable() const;

   private:
    std::vector<EnvelopeDescriptor> items_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
