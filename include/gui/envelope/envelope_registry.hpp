#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "cuda/typedef.cuh"
#include "cuda/cuda_matrix.cuh"
#include "system/envelope.hpp"

namespace PHOENIX {
class Solver;
}

namespace PHOENIX::Gui {

// Registry entry for a matrix slot the envelope editor can target.
struct EnvelopeDescriptor {
    std::string                label;
    Envelope*                  source_env   = nullptr;
    CUDAMatrix<Type::real>*    real_target  = nullptr; // pump+/-, potential+/-
    CUDAMatrix<Type::complex>* cmplx_target = nullptr; // pulse+/-, psi+/-, n+/-
    Type::host_vector<Type::complex>* host_target = nullptr; // initial_state+/- (host only)
    bool                       is_complex   = false;
    Envelope::Polarization     polarization = Envelope::Polarization::Plus;
    bool                       available    = true;
    std::string                unavail_reason;
};

class EnvelopeRegistry {
   public:
    // Populate from all targetable matrices the solver exposes. Plus and
    // minus polarizations come from one shared row table.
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
