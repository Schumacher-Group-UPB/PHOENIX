#ifdef SFML_RENDER

#include "source/gui/sfml/envelope/envelope_registry.hpp"

#include "solver/solver.hpp"

namespace PHOENIX::Gui {

void EnvelopeRegistry::build( Solver& solver ) {
    items_.clear();
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    const std::string tip = "Not allocated at startup. Re-run with -dense to enable.";

    auto add = [&]( const std::string& label,
                    Envelope* env,
                    CUDAMatrix<Type::real>*    rt,
                    CUDAMatrix<Type::complex>* ct,
                    bool is_complex,
                    Envelope::Polarization pol,
                    bool avail ) {
        EnvelopeDescriptor d;
        d.label          = label;
        d.source_env     = env;
        d.real_target    = rt;
        d.cmplx_target   = ct;
        d.is_complex     = is_complex;
        d.polarization   = pol;
        d.available      = avail;
        d.unavail_reason = avail ? "" : tip;
        items_.push_back( std::move( d ) );
    };

    // Helper for initial-state entries: write to host_vector AND sync to CUDAMatrix
    auto add_init = [&]( const std::string& label,
                         Type::host_vector<Type::complex>* hv,
                         CUDAMatrix<Type::complex>* cm,
                         Envelope::Polarization pol ) {
        EnvelopeDescriptor d;
        d.label        = label;
        d.cmplx_target = cm;
        d.host_target  = hv;
        d.is_complex   = true;
        d.polarization = pol;
        d.available    = true;
        items_.push_back( std::move( d ) );
    };

    // One row table covering both polarizations: minus rows are added only in
    // twin mode, with the matching minus matrices.
    const bool twin = sys.use_twin_mode;
    struct Pol {
        const char*            suffix;
        Envelope::Polarization pol;
    };
    const Pol pols[] = { { "+", Envelope::Polarization::Plus },
                         { "-", Envelope::Polarization::Minus } };

    for ( int pi = 0; pi < ( twin ? 2 : 1 ); pi++ ) {
        const auto& P     = pols[pi];
        const bool  minus = ( pi == 1 );

        // ---- Pump / potential / pulse ----
        add( std::string( "pump" ) + P.suffix,      &sys.pump,
             minus ? &mat.pump_minus : &mat.pump_plus,           nullptr, false, P.pol, sys.use_pumps );
        add( std::string( "potential" ) + P.suffix, &sys.potential,
             minus ? &mat.potential_minus : &mat.potential_plus, nullptr, false, P.pol, sys.use_potentials );
        add( std::string( "pulse" ) + P.suffix,     &sys.pulse,
             nullptr, minus ? &mat.pulse_minus : &mat.pulse_plus, true,   P.pol, sys.use_pulses );
    }

    for ( int pi = 0; pi < ( twin ? 2 : 1 ); pi++ ) {
        const auto& P     = pols[pi];
        const bool  minus = ( pi == 1 );

        // ---- Live wavefunction (Psi) ----
        add( std::string( "Psi" ) + P.suffix, nullptr, nullptr,
             minus ? &mat.wavefunction_minus : &mat.wavefunction_plus, true, P.pol, true );
    }

    // ---- Reservoir (n) ----
    if ( sys.use_reservoir ) {
        for ( int pi = 0; pi < ( twin ? 2 : 1 ); pi++ ) {
            const auto& P     = pols[pi];
            const bool  minus = ( pi == 1 );
            add( std::string( "n" ) + P.suffix, nullptr, nullptr,
                 minus ? &mat.reservoir_minus : &mat.reservoir_plus, true, P.pol, true );
        }
    }

    // ---- Initial state (writes host buffer AND re-seeds running wavefunction) ----
    add_init( "init+", &mat.initial_state_plus, &mat.wavefunction_plus, Envelope::Polarization::Plus );
    if ( twin )
        add_init( "init-", &mat.initial_state_minus, &mat.wavefunction_minus, Envelope::Polarization::Minus );
}

int EnvelopeRegistry::firstAvailable() const {
    for ( int i = 0; i < count(); i++ )
        if ( items_[i].available ) return i;
    return 0;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
