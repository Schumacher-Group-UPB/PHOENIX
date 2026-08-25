#ifdef SFML_RENDER

#include "gui/envelope/envelope_registry.hpp"

#include "solver/solver.hpp"

namespace PHOENIX::Gui {

void EnvelopeRegistry::build( Solver& solver ) {
    items_.clear();
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    const std::string tip = "Not allocated at startup. Re-run with -dense to enable.";

    // One descriptor builder: `hv` is non-null only for initial-state entries
    // (write host buffer + re-seed the running wavefunction). avail=false marks
    // a not-allocated row with an explanatory reason.
    auto add = [&]( const std::string& label, Envelope* env,
                    DeviceMatrix<Type::real>* rt, DeviceMatrix<Type::complex>* ct,
                    Type::host_vector<Type::complex>* hv,
                    bool is_complex, Envelope::Polarization pol, bool avail = true ) {
        EnvelopeDescriptor d;
        d.label          = label;
        d.source_env     = env;
        d.real_target    = rt;
        d.cmplx_target   = ct;
        d.host_target    = hv;
        d.is_complex     = is_complex;
        d.polarization   = pol;
        d.available      = avail;
        d.unavail_reason = avail ? "" : tip;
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
             minus ? &mat.pump_minus : &mat.pump_plus,           nullptr, nullptr, false, P.pol, sys.use_pumps );
        add( std::string( "potential" ) + P.suffix, &sys.potential,
             minus ? &mat.potential_minus : &mat.potential_plus, nullptr, nullptr, false, P.pol, sys.use_potentials );
        add( std::string( "pulse" ) + P.suffix,     &sys.pulse,
             nullptr, minus ? &mat.pulse_minus : &mat.pulse_plus, nullptr, true,   P.pol, sys.use_pulses );

        // ---- Live wavefunction (Psi) ----
        add( std::string( "Psi" ) + P.suffix, nullptr, nullptr,
             minus ? &mat.wavefunction_minus : &mat.wavefunction_plus, nullptr, true, P.pol, true );

        // ---- Reservoir (n) ----
        if ( sys.use_reservoir )
            add( std::string( "n" ) + P.suffix, nullptr, nullptr,
                 minus ? &mat.reservoir_minus : &mat.reservoir_plus, nullptr, true, P.pol, true );

        // ---- Initial state (writes host buffer AND re-seeds running wavefunction) ----
        add( std::string( "init" ) + P.suffix, nullptr, nullptr,
             minus ? &mat.wavefunction_minus : &mat.wavefunction_plus,
             minus ? &mat.initial_state_minus : &mat.initial_state_plus,
             true, P.pol, true );
    }
}

int EnvelopeRegistry::firstAvailable() const {
    for ( int i = 0; i < count(); i++ )
        if ( items_[i].available ) return i;
    return -1;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
