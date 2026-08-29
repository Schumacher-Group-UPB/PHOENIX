#ifdef SFML_RENDER

#include "gui/envelope/envelope_registry.hpp"

#include "solver/solver.hpp"

namespace PHOENIX::Gui {

namespace {

// The row set is described once, here, and consumed twice: buildFromSystem()
// creates the descriptors from it and build() walks it again in the same order
// to attach the device/host targets. Keeping the iteration in one place is what
// guarantees the two halves cannot drift apart.
struct Pol {
    const char*            suffix;
    Envelope::Polarization pol;
};
constexpr Pol kPols[] = { { "+", Envelope::Polarization::Plus },
                          { "-", Envelope::Polarization::Minus } };

// Calls fn( polarization_index ) for every polarization this system uses.
template <typename F>
void forEachPolarization( const SystemParameters& sys, F&& fn ) {
    for ( int pi = 0; pi < ( sys.use_twin_mode ? 2 : 1 ); pi++ )
        fn( pi );
}

} // namespace

void EnvelopeRegistry::buildFromSystem( SystemParameters& sys ) {
    items_.clear();

    const std::string tip = "Not allocated at startup. Re-run with -dense to enable.";

    // Targets stay null here: they are device- and solver-owned, and this half
    // must be valid without a solver. avail=false marks a not-allocated row with
    // an explanatory reason.
    auto add = [&]( const std::string& label, Envelope* env,
                    bool is_complex, Envelope::Polarization pol, bool avail = true ) {
        EnvelopeDescriptor d;
        d.label          = label;
        d.source_env     = env;
        d.is_complex     = is_complex;
        d.polarization   = pol;
        d.available      = avail;
        d.unavail_reason = avail ? "" : tip;
        items_.push_back( std::move( d ) );
    };

    forEachPolarization( sys, [&]( int pi ) {
        const auto& P = kPols[pi];

        // ---- Pump / potential / pulse ----
        add( std::string( "pump" ) + P.suffix,      &sys.pump,      false, P.pol, sys.use_pumps );
        add( std::string( "potential" ) + P.suffix, &sys.potential, false, P.pol, sys.use_potentials );
        add( std::string( "pulse" ) + P.suffix,     &sys.pulse,     true,  P.pol, sys.use_pulses );

        // ---- Live wavefunction (Psi) ----
        // No source envelope: Psi is solver state, not something an envelope
        // parameter set describes.
        add( std::string( "Psi" ) + P.suffix, nullptr, true, P.pol, true );

        // ---- Reservoir (n) ----
        if ( sys.use_reservoir )
            add( std::string( "n" ) + P.suffix, nullptr, true, P.pol, true );

        // ---- Initial state (writes host buffer AND re-seeds running wavefunction) ----
        // source_env is deliberately null, NOT an oversight. The obvious value
        // is &sys.initial_state — that is exactly the envelope
        // solver_initialization.cpp evaluates into matrix.initial_state_± before
        // seeding the wavefunction from it — and a setup workspace will need it
        // there so init± edits have somewhere to be staged. It cannot be switched
        // on until that path exists, because three sites branch on the pointer:
        //
        //   envelope_apply.cu:206      *desc.source_env = Envelope{}, then rebuilds
        //                              it purely from the editor panel — applying to
        //                              init± would DESTROY whatever the user's
        //                              --initialState contained that the panel
        //                              cannot express. Data loss, not just a delta.
        //   envelope_model.cu:52       would prefill the editor from the envelope
        //                              instead of loading a matrix snapshot.
        //   envelope_editor_window.cu:209  would start recording --initialState
        //                              timeline events on apply.
        //
        // Flip this to &sys.initial_state in the same change that splits apply
        // into "stage" and "write back" (writeBackSourceEnvelope()) — never before.
        add( std::string( "init" ) + P.suffix, nullptr, true, P.pol, true );
    } );
}

void EnvelopeRegistry::build( Solver& solver ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    buildFromSystem( sys );

    // Second pass: attach the device/host targets to the rows just created, in
    // the same order buildFromSystem() emitted them.
    size_t idx = 0;
    forEachPolarization( sys, [&]( int pi ) {
        const bool minus = ( pi == 1 );

        items_[idx++].real_target  = minus ? &mat.pump_minus : &mat.pump_plus;
        items_[idx++].real_target  = minus ? &mat.potential_minus : &mat.potential_plus;
        items_[idx++].cmplx_target = minus ? &mat.pulse_minus : &mat.pulse_plus;
        items_[idx++].cmplx_target = minus ? &mat.wavefunction_minus : &mat.wavefunction_plus;

        if ( sys.use_reservoir )
            items_[idx++].cmplx_target = minus ? &mat.reservoir_minus : &mat.reservoir_plus;

        auto& init          = items_[idx++];
        init.cmplx_target   = minus ? &mat.wavefunction_minus : &mat.wavefunction_plus;
        init.host_target    = minus ? &mat.initial_state_minus : &mat.initial_state_plus;
    } );
}

int EnvelopeRegistry::firstAvailable() const {
    for ( int i = 0; i < count(); i++ )
        if ( items_[i].available ) return i;
    return -1;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
