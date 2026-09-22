#ifdef SFML_RENDER

#include "gui/core/matrix_registry.hpp"

#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX::Gui {

namespace {

// Display label for a declared matrix name. The GP names reproduce the
// historical panel labels exactly (so layouts saved by name keep resolving);
// any other declared name is shown verbatim. The system grammar has no
// `display` attribute yet, so the mapping lives here rather than in the
// document.
std::string matrixDisplayLabel( const std::string& name ) {
    if ( name == "psi" || name == "psi_plus" )   return "Psi+";
    if ( name == "psi_minus" )                   return "Psi-";
    if ( name == "n" || name == "n_plus" )       return "n+";
    if ( name == "n_minus" )                     return "n-";
    if ( name == "pump" || name == "pump_plus" ) return "pump+";
    if ( name == "pump_minus" )                  return "pump-";
    if ( name == "potential" || name == "potential_plus" ) return "potential+";
    if ( name == "potential_minus" )             return "potential-";
    if ( name == "pulse" || name == "pulse_plus" ) return "pulse+";
    if ( name == "pulse_minus" )                 return "pulse-";
    if ( name == "fft" || name == "fft_plus" )   return "FFT+";
    if ( name == "fft_minus" )                   return "FFT-";
    if ( name == "fft_mask" || name == "fft_mask_plus" ) return "FFT mask+";
    if ( name == "fft_mask_minus" )              return "FFT mask-";
    if ( name == "rk_error" )                    return "Debug: RK error";
    return name;
}

} // namespace

void MatrixRegistry::build( Solver& solver ) {
    items_.clear();

    auto& mat = solver.matrix;

    // One row per declared matrix slot. Slots that are declared but not bound to
    // concrete storage (the temporal-amplitude matrices) are skipped; every
    // bound slot is shown, greyed out when it was not allocated for this run.
    for ( const PHOENIX::System::MatrixSlot& slot : mat.registry().slots() ) {
        auto h = mat.handleFor( slot.name );
        if ( !h.bound ) continue;

        const bool constructed = h.complex_mat ? h.complex_mat->getTotalSize() > 0
                               : h.real_mat    ? h.real_mat->getTotalSize() > 0
                                               : false;

        MatrixDescriptor d;
        d.name        = slot.name;
        d.label       = matrixDisplayLabel( slot.name );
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
