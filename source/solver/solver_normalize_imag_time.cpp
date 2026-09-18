
#include "core/types.hpp"
#include <cmath>
#include <iostream>
#include "solver/solver.hpp"

void PHOENIX::Solver::normalizeImaginaryTimePropagation() {
    // C1 subplan 10 / D-C1-28: the normalization targets are the declared state
    // components annotated `& normalize` (GP marks the wavefunction and the
    // reservoir). Iterating the component handles removes the GP name
    // hard-coding; the annotation decides which components participate.
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.normalize ) continue;

        Type::real sum = c.current->norm();
        if ( sum < 1e-10 ) sum = 1.0;

        const Type::real scale = std::sqrt( system.imag_time_amplitude / ( sum * system.p.dV ) );
        c.current->transform( [scale] PHOENIX_HOST_DEVICE( Type::complex val ) { return val * scale; } );
    }
}
