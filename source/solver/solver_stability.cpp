/**
 * @file solver_stability.cpp
 * @brief Divergence guard and nonlinear stability bound of the Solver.
 */

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "analysis/expression_reduce.hpp"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX {

namespace {

template <typename T>
/**
 * @brief Reduces a row-major grid to the maximum magnitude of each stride x stride block.
 * @tparam T Element type (`Type::complex` or `Type::real`); each result holds the block's largest magnitude.
 * @param[in] data [const T*] Grid of `n_c * n_r` elements.
 * @param[in] n_c [int] Columns.
 * @param[in] n_r [int] Rows.
 * @param[in] stride [int] Block edge in cells.
 * @param[out] out_c [int&] Columns of the result.
 * @param[out] out_r [int&] Rows of the result.
 * @return [std::vector<T>] The reduced grid.
 */
std::vector<T> blockMagnitudeMax( const T* data, int n_c, int n_r, int stride, int& out_c, int& out_r ) {
    out_c = ( n_c + stride - 1 ) / stride;
    out_r = ( n_r + stride - 1 ) / stride;
    std::vector<T> out( std::size_t( out_c ) * std::size_t( out_r ), T( 0 ) );
    for ( int r = 0; r < n_r; ++r ) {
        const T* row = data + std::size_t( r ) * std::size_t( n_c );
        T*       dst = out.data() + std::size_t( r / stride ) * std::size_t( out_c );
        for ( int c = 0; c < n_c; ++c ) {
            const auto m = std::abs( row[c] );
            if ( std::abs( dst[c / stride] ) < m ) dst[c / stride] = T( m );
        }
    }
    return out;
}

}

double Solver::evaluateNonlinearOmega( bool from_initial ) {
    if ( !stability_expr_.valid() ) return 0.0;

    const int stride = std::max( 1, int( std::ceil( std::sqrt( double( system.p.N_c ) * double( system.p.N_r )
                                                                 / double( kStabilityEvalCells ) ) ) ) );
    std::deque<std::vector<Type::complex>> reduced_complex;
    std::deque<std::vector<Type::real>>    reduced_real;
    std::vector<std::pair<std::string, Analysis::MatrixSlice>> slices;
    std::map<std::string, double> scalars;
    bool names_matrix = false;
    for ( const std::string& name : stability_expr_.identifiers() ) {
        if ( System::activeDocument().findMatrix( name ) >= 0 ) {
            names_matrix = true;
            MatrixContainer::SlotHandle h = matrix.handleFor( name );
            if ( !h.bound || h.tagged ) continue;

            const Type::complex* cdata = nullptr;
            const Type::real*    rdata = nullptr;
            std::size_t          n     = 0;
            if ( from_initial ) {
                if ( !h.initial_host ) continue;
                cdata = h.initial_host->data();
                n     = h.initial_host->size();
            } else if ( h.complex_mat ) {
                h.complex_mat->syncDisplayAggregate();
                const auto& v = h.complex_mat->getDisplayData();
                cdata = v.data();
                n     = v.size();
            } else if ( h.real_mat ) {
                h.real_mat->syncDisplayAggregate();
                const auto& v = h.real_mat->getDisplayData();
                rdata = v.data();
                n     = v.size();
            }

            Analysis::MatrixSlice s;
            s.n_c        = int( system.p.N_c );
            s.n_r        = int( system.p.N_r );
            s.is_complex = cdata != nullptr;
            s.n          = n;
            if ( n != std::size_t( s.n_c ) * std::size_t( s.n_r ) ) continue;
            if ( stride > 1 ) {
                int c = 0, r = 0;
                if ( cdata ) {
                    reduced_complex.push_back( blockMagnitudeMax( cdata, s.n_c, s.n_r, stride, c, r ) );
                    cdata = reduced_complex.back().data();
                } else {
                    reduced_real.push_back( blockMagnitudeMax( rdata, s.n_c, s.n_r, stride, c, r ) );
                    rdata = reduced_real.back().data();
                }
                s.n_c = c;
                s.n_r = r;
                s.n   = std::size_t( c ) * std::size_t( r );
            }
            s.cdata = cdata;
            s.rdata = rdata;
            if ( s.ok() ) slices.emplace_back( name, s );
            continue;
        }
        const ParamValue v = system.resolveIdentifier( name );
        if ( const auto* r = std::get_if<Type::real>( &v ) ) scalars[name] = double( *r );
        else if ( const auto* i = std::get_if<int>( &v ) ) scalars[name] = double( *i );
        else if ( const auto* b = std::get_if<bool>( &v ) ) scalars[name] = *b ? 1.0 : 0.0;
        else throw std::runtime_error( "stability_omega: '" + name + "' is not a real scalar" );
    }
    const Type::real zero = 0;
    if ( slices.empty() ) {
        if ( names_matrix ) return 0.0;
        Analysis::MatrixSlice unit;
        unit.rdata = &zero;
        unit.n = unit.n_c = unit.n_r = 1;
        slices.emplace_back( std::string(), unit );
    }

    const double omega = Analysis::reduceExpression( stability_expr_, slices, scalars, "absmax",
                                                     double( system.p.L_x ), double( system.p.L_y ) );
    return std::isfinite( omega ) ? omega : 0.0;
}

void Solver::initializeStability() {
    const std::string& text = System::activeDocument().stability_omega;
    if ( text.empty() ) return;

    std::string error;
    if ( !Analysis::ObservableExpr::parse( text, stability_expr_, error ) )
        throw std::runtime_error( "stability_omega: " + error );

    stability_constant_ = std::none_of( stability_expr_.identifiers().begin(), stability_expr_.identifiers().end(),
                                        []( const std::string& name ) {
                                            return System::activeDocument().findMatrix( name ) >= 0;
                                        } );
    last_finite_t_ = double( system.p.t );
    const double omega = evaluateNonlinearOmega( true );
    if ( omega > nonlinear_omega_ ) {
        nonlinear_omega_ = omega;
        limitTimestep( omega );
    }
}

bool Solver::checkStability() {
    if ( divergence_.diverged ) return false;
    if ( matrix.components().empty() ) return true;

    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !c.current ) continue;
        c.current->syncDisplayAggregate();
        double sum = 0.0;
        for ( const Type::complex& z : c.current->getDisplayData() )
            sum += double( z.real() ) * double( z.real() ) + double( z.imag() ) * double( z.imag() );
        if ( std::isfinite( sum ) ) continue;
        divergence_ = { true, double( system.p.t ), last_finite_t_, system.iteration };
        return false;
    }
    last_finite_t_ = double( system.p.t );

    if ( stability_expr_.valid() && !stability_constant_ ) {
        const double omega = evaluateNonlinearOmega( false );
        if ( omega > nonlinear_omega_ ) {
            nonlinear_omega_ = omega;
            limitTimestep( omega );
        }
    }
    return true;
}

double Solver::suggestedTimestep() const {
    double step = 0.5 * double( system.p.dt );
    const double omega = ( kinetic_omega_ ? double( *kinetic_omega_ ) : 0.0 ) + nonlinear_omega_;
    if ( tableau_.stages() > 0 && omega > 0.0 )
        step = std::min( step, tableau_.stableTimestep( omega, kStabilitySafety ) );
    return step;
}

}
