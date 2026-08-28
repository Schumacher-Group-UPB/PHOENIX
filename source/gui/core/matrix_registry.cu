#ifdef SFML_RENDER

#include "gui/core/matrix_registry.hpp"

#include "solver/solver.hpp"

namespace PHOENIX::Gui {

void MatrixRegistry::build( Solver& solver ) {
    items_.clear();

    auto& sys = solver.system;
    auto& mat = solver.matrix;

    auto add = [&]( const char* label,
                    DeviceMatrix<Type::complex>* cm,
                    DeviceMatrix<Type::real>*    rm,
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

    // Per-polarization row set; `enabled` gates availability (reservoir/pump/
    // potential/pulse/fft are only present in some simulations). Plus is always
    // registered; minus only in twin mode.
    const auto addRows = [&]( const char* pol,
                              DeviceMatrix<Type::complex>& psi,
                              DeviceMatrix<Type::complex>& reservoir,
                              DeviceMatrix<Type::complex>& pulse,
                              DeviceMatrix<Type::complex>& fft_display,
                              DeviceMatrix<Type::real>&    pump,
                              DeviceMatrix<Type::real>&    potential,
                              DeviceMatrix<Type::real>&    fft_mask_display ) {
        const std::string p( pol );
        add( ( "Psi" + p ).c_str(),            &psi,       nullptr,   false );
        add( ( "n" + p ).c_str(),              &reservoir, nullptr,   false, sys.use_reservoir  );
        add( ( "pump" + p ).c_str(),           nullptr,    &pump,     false, sys.use_pumps      );
        add( ( "potential" + p ).c_str(),      nullptr,    &potential, false, sys.use_potentials );
        add( ( "pulse" + p ).c_str(),          &pulse,     nullptr,   false, sys.use_pulses     );
        if ( sys.use_fft_mask ) {
            add( ( "FFT" + p ).c_str(),      &fft_display,     nullptr,                     false );
            add( ( "FFT mask" + p ).c_str(), nullptr,          &fft_mask_display,           false );
        }
    };

    addRows( "+", mat.wavefunction_plus, mat.reservoir_plus, mat.pulse_plus,
             mat.fft_display_plus, mat.pump_plus, mat.potential_plus, mat.fft_mask_display_plus );
    if ( sys.use_twin_mode )
        addRows( "-", mat.wavefunction_minus, mat.reservoir_minus, mat.pulse_minus,
                 mat.fft_display_minus, mat.pump_minus, mat.potential_minus, mat.fft_mask_display_minus );

    // --- Debug / diagnostic ---
    add( "Debug: RK error", nullptr, &mat.rk_error, false );
}

void MatrixRegistry::detach() {
    // Labels survive so a panel bound to "Psi+" keeps its identity across a
    // stop/relaunch; only the device-backed part goes away.
    for ( auto& d : items_ ) {
        d.complex_mat = nullptr;
        d.real_mat    = nullptr;
        d.available   = false;
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
