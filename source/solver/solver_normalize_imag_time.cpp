/**
 * @file solver_normalize_imag_time.cpp
 * @brief Norm renormalization for imaginary-time propagation.
 */

#include "core/types.hpp"
#include <cmath>
#include <iostream>
#include "solver/solver.hpp"

void PHOENIX::Solver::normalizeImaginaryTimePropagation() {
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.normalize ) continue;

        Type::real sum = c.current->norm();
        if ( sum < 1e-10 ) sum = 1.0;

        const Type::real scale = std::sqrt( system.imag_time_amplitude / ( sum * system.p.dV ) );
        c.current->transform( [scale] PHOENIX_HOST_DEVICE( Type::complex val ) { return val * scale; } );
    }
}
