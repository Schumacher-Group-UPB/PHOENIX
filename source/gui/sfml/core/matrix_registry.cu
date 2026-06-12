#ifdef SFML_RENDER

#include "source/gui/sfml/core/matrix_registry.hpp"

#include "solver/solver.hpp"

namespace PHOENIX::Gui {

void MatrixRegistry::build( Solver& solver ) {
    items_.clear();

    auto& sys = solver.system;
    auto& mat = solver.matrix;

    auto add = [&]( const char* label,
                    CUDAMatrix<Type::complex>* cm,
                    CUDAMatrix<Type::real>*    rm,
                    bool phase,
                    bool avail = true ) {
        MatrixDescriptor d;
        d.label       = label;
        d.complex_mat = cm;
        d.real_mat    = rm;
        d.is_phase    = phase;
        d.available   = avail;
        items_.push_back( std::move( d ) );
    };

    // --- Plus components (always present) ---
    add( "Psi+",            &mat.wavefunction_plus,  nullptr,              false );
    add( "n+",              &mat.reservoir_plus,     nullptr,              false, sys.use_reservoir  );
    add( "pump+",           nullptr,                 &mat.pump_plus,       false, sys.use_pumps      );
    add( "potential+",      nullptr,                 &mat.potential_plus,  false, sys.use_potentials );
    add( "pulse+",          &mat.pulse_plus,         nullptr,              false, sys.use_pulses     );
    if ( sys.use_fft_mask ) {
        add( "FFT+",      &mat.fft_display_plus,      nullptr,                    false );
        add( "FFT mask+", nullptr,                     &mat.fft_mask_display_plus, false );
    }

    // --- Minus components (twin mode only) ---
    if ( sys.use_twin_mode ) {
        add( "Psi-",            &mat.wavefunction_minus, nullptr,              false );
        add( "n-",              &mat.reservoir_minus,    nullptr,              false, sys.use_reservoir  );
        add( "pump-",           nullptr,                 &mat.pump_minus,      false, sys.use_pumps      );
        add( "potential-",      nullptr,                 &mat.potential_minus, false, sys.use_potentials );
        add( "pulse-",          &mat.pulse_minus,        nullptr,              false, sys.use_pulses     );
        if ( sys.use_fft_mask ) {
            add( "FFT-",      &mat.fft_display_minus,      nullptr,                     false );
            add( "FFT mask-", nullptr,                      &mat.fft_mask_display_minus, false );
        }
    }

    // --- Debug / diagnostic ---
    add( "Debug: RK error", nullptr, &mat.rk_error, false );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
