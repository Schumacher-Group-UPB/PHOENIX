#ifdef SFML_RENDER

#include "gui/envelope/envelope_registry.hpp"

#include "solver/solver.hpp"
#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"

namespace PHOENIX::Gui {

namespace {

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

    // C1 subplan 19: one row per declared `& envelope` matrix (no target /
    // polarization expansion). Targets stay null here — they are device- and
    // solver-owned, so this half is valid without a solver.
    for ( const System::EnvelopeSlot& slot : reg.slots() ) {
        const System::MatrixDecl* md = doc.matrix( slot.name );

        EnvelopeDescriptor d;
        d.label        = slot.name;
        d.source_env   = slot.envelope;
        d.is_complex   = slot.is_complex;
        d.polarization = Envelope::Polarization::Both;
        d.available    = md ? matrixActive( *md, sys ) : true;
        d.unavail_reason = d.available ? "" : "Not allocated at startup. Re-run with -dense to enable.";
        items_.push_back( std::move( d ) );
    }
}

void EnvelopeRegistry::build( Solver& solver ) {
    auto& sys = solver.system;
    auto& mat = solver.matrix;

    buildFromSystem( sys );

    // Second pass: attach the device/host targets to the rows just created, in
    // the same slot order buildFromSystem() emitted them.
    size_t idx = 0;
    for ( const System::EnvelopeSlot& slot : sys.envelope_registry.slots() ) {
        if ( idx >= items_.size() ) break;
        auto& d = items_[idx++];

        auto h = mat.handleFor( slot.name );
        if ( h.state ) {
            d.host_target  = h.initial_host;
            d.cmplx_target = h.complex_mat;
        } else if ( h.real_mat ) {
            d.real_target = h.real_mat;
        } else if ( h.complex_mat ) {
            d.cmplx_target = h.complex_mat;
        } else {
            // Unbound slot (e.g. an initial-condition envelope): the state that
            // copies it owns the host initial vector.
            for ( const MatrixContainer::StateComponent& c : mat.components() ) {
                if ( !c.initial ) continue;
                const System::MatrixSlot* ms = mat.registry().slot( c.name );
                if ( !ms ) continue;
                bool refs = false;
                for ( const System::InitLayer& l : ms->init )
                    if ( ( l.kind == System::InitKind::Envelope || l.kind == System::InitKind::Copy ) && l.arg == slot.name ) {
                        refs = true;
                        break;
                    }
                if ( refs ) { d.host_target = c.initial; break; }
            }
        }

        const bool constructed = h.complex_mat ? h.complex_mat->getTotalSize() > 0
                               : h.real_mat    ? h.real_mat->getTotalSize() > 0
                                               : false;
        if ( !constructed && !d.host_target ) {
            d.available      = false;
            d.unavail_reason = "Not allocated at startup. Re-run with -dense to enable.";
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
