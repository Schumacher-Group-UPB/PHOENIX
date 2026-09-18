#ifdef SFML_RENDER

#include "gui/envelope/envelope_registry.hpp"

#include "solver/solver.hpp"
#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// The polarity suffix shown when a slot resolves to more than one target matrix
// (the gptetm `_plus`/`_minus` twin set). A single-target slot keeps the plain
// slot name.
std::string polaritySuffix( Envelope::Polarization p ) {
    return p == Envelope::Polarization::Minus ? "-" : "+";
}

// Allocation gate for a target matrix, from its declared `only_when` guard.
// Mirrors MatrixRegistry's gate so the envelope rows agree with the matrix rows.
bool matrixActive( const System::MatrixDecl& md, const SystemParameters& sys ) {
    if ( sys.use_dense ) return true;
    if ( !md.only_when ) return true;
    const auto it = sys.guard_defines.find( *md.only_when );
    return it == sys.guard_defines.end() || it->second != 0;
}

} // namespace

void EnvelopeRegistry::buildFromSystem( SystemParameters& sys ) {
    items_.clear();

    const System::SystemDocument& doc = System::activeDocument();
    const auto&                   reg = sys.envelope_registry;

    // One row per (declared slot, resolved target). Targets stay null here: they
    // are device- and solver-owned, so this half is valid without a solver.
    for ( const System::EnvelopeSlot& slot : reg.slots() ) {
        const auto targets = reg.targets( doc, slot );
        const bool multi   = targets.size() > 1;

        for ( const System::EnvelopeTarget& t : targets ) {
            const System::MatrixDecl* md       = doc.matrix( t.matrix );
            const bool                is_state = md && md->role == System::MatrixRole::State;

            EnvelopeDescriptor d;
            d.label = slot.name + ( multi ? polaritySuffix( t.polarization ) : std::string() );
            // A state-target slot is an initial-condition editor: it must NOT
            // carry a source_env, or applying it would clobber the user's
            // --initialState text (the pre-C1 init+/- behaviour).
            d.source_env   = is_state ? nullptr : slot.envelope;
            d.is_complex   = slot.is_complex;
            d.polarization = t.polarization;
            d.available    = md ? matrixActive( *md, sys ) : true;
            d.unavail_reason = d.available ? "" : "Not allocated at startup. Re-run with -dense to enable.";
            items_.push_back( std::move( d ) );
        }
    }
}

void EnvelopeRegistry::build( Solver& solver ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    buildFromSystem( sys );

    // Second pass: attach the device/host targets to the rows just created, in
    // the same slot/target order buildFromSystem() emitted them.
    const System::SystemDocument& doc = System::activeDocument();
    const auto&                   reg = sys.envelope_registry;

    size_t idx = 0;
    for ( const System::EnvelopeSlot& slot : reg.slots() ) {
        for ( const System::EnvelopeTarget& t : reg.targets( doc, slot ) ) {
            if ( idx >= items_.size() ) break;
            auto& d = items_[idx++];

            auto h = mat.handleFor( t.matrix );
            if ( h.state ) {
                d.host_target  = h.initial_host;
                d.cmplx_target = h.complex_mat;
            } else if ( h.real_mat ) {
                d.real_target = h.real_mat;
            } else if ( h.complex_mat ) {
                d.cmplx_target = h.complex_mat;
            }

            const bool constructed = h.complex_mat ? h.complex_mat->getTotalSize() > 0
                                   : h.real_mat    ? h.real_mat->getTotalSize() > 0
                                                   : false;
            if ( !constructed ) {
                d.available      = false;
                d.unavail_reason = "Not allocated at startup. Re-run with -dense to enable.";
            }
        }
    }
}

int EnvelopeRegistry::firstAvailable() const {
    for ( int i = 0; i < count(); i++ )
        if ( items_[i].available ) return i;
    return -1;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
