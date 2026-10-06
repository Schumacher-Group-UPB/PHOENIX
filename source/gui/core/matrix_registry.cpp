#ifdef SFML_RENDER

#include "gui/core/matrix_registry.hpp"

#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX::Gui {

void MatrixRegistry::build( Solver& solver ) {
    items_.clear();

    auto& mat = solver.matrix;

    // One row per declared grid matrix slot. The synthesized `<slot>_amp` /
    // `<slot>_amp_next` temporal amplitudes are 1-D buffers, not displayable
    // grid matrices, and are excluded; slots declared but not bound to concrete
    // storage are skipped too. Every grid slot is shown, including the `& regen`
    // noise field (dW), greyed out when it was not allocated for this run.
    for ( const PHOENIX::System::MatrixSlot& slot : mat.registry().slots() ) {
        if ( !slot.grid ) continue;
        auto h = mat.handleFor( slot.name );
        if ( !h.bound ) continue;

        const bool constructed = h.complex_mat ? h.complex_mat->getTotalSize() > 0
                               : h.real_mat    ? h.real_mat->getTotalSize() > 0
                                               : false;

        MatrixDescriptor d;
        d.name        = slot.name;
        d.label       = slot.label.empty() ? slot.name : slot.label;
        d.group       = slot.group ? *slot.group : std::string();
        d.role        = (int)slot.role;
        d.complex_mat = h.complex_mat;
        d.real_mat    = h.real_mat;
        d.available   = slot.active && constructed;
        items_.push_back( std::move( d ) );
    }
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
