/**
 * @file envelope_evaluate.cpp
 * @brief Host-side evaluation of an envelope: spatial buffers and temporal amplitudes.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "misc/print.hpp"
#include "system/envelope.hpp"
#include "system/envelope_expression.hpp"

namespace PHOENIX {

namespace {

using Env = PHOENIX::Envelope;

/**
 * @brief Applies the motion of term @p c to a grid coordinate, giving the coordinate relative to the term centre.
 * The term centre is shifted by the move offset at time @p t, and the result is rotated by the move angle.
 * @param[in] e [const Env&] Envelope owning the term.
 * @param[in] c [int] Spatial term index.
 * @param[in] cx [double] Grid x coordinate.
 * @param[in] cy [double] Grid y coordinate.
 * @param[in] t [PHOENIX::Type::real] Simulation time.
 * @param[out] rx [PHOENIX::Type::real&] Receives the x coordinate relative to the moved centre.
 * @param[out] ry [PHOENIX::Type::real&] Receives the y coordinate relative to the moved centre.
 */
inline void centeredCoordinates( const Env& e, int c, double cx, double cy, PHOENIX::Type::real t,
                                 PHOENIX::Type::real& rx, PHOENIX::Type::real& ry ) {
    const Env::Move mk = c < (int)e.move_kind.size() ? e.move_kind[c] : Env::Move::None;
    PHOENIX::Type::real mox = 0.0, moy = 0.0, mang = 0.0;
    if ( mk == Env::Move::Custom ) {
        if ( c < (int)e.move_points.size() ) evaluateCustomMove( e.move_points[c], t, mox, moy );
    } else {
        const EnvelopeMoveState mv = evaluateEnvelopeMove(
            mk,
            c < (int)e.move_p1.size() ? e.move_p1[c] : 0.0,
            c < (int)e.move_p2.size() ? e.move_p2[c] : 0.0,
            c < (int)e.move_p3.size() ? e.move_p3[c] : 0.0,
            c < (int)e.move_p4.size() ? e.move_p4[c] : 0.0, t );
        mox = mv.offset_x;
        moy = mv.offset_y;
        mang = mv.angle;
    }
    rx = cx - e.x[c] - mox;
    ry = cy - e.y[c] - moy;
    if ( mang != 0.0 ) {
        const PHOENIX::Type::real ca = std::cos( mang );
        const PHOENIX::Type::real sa = std::sin( mang );
        const PHOENIX::Type::real nx = rx * ca - ry * sa;
        const PHOENIX::Type::real ny = rx * sa + ry * ca;
        rx = nx;
        ry = ny;
    }
}

/**
 * @brief Samples a loaded matrix bilinearly at a fractional node index.
 * @param[in] grid [const PHOENIX::Type::complex*] Row-major matrix of `n_c * n_r` values.
 * @param[in] n_c [Type::uint32] Columns.
 * @param[in] n_r [Type::uint32] Rows.
 * @param[in] col [double] Fractional column; clamped to `[0, n_c - 1]`.
 * @param[in] row [double] Fractional row; clamped to `[0, n_r - 1]`.
 * @return [PHOENIX::Type::complex] The interpolated value.
 */
inline PHOENIX::Type::complex sampleBilinear( const PHOENIX::Type::complex* grid, Type::uint32 n_c, Type::uint32 n_r,
                                              double col, double row ) {
    col = std::clamp( col, 0.0, double( n_c - 1 ) );
    row = std::clamp( row, 0.0, double( n_r - 1 ) );
    const Type::uint32 c0 = std::min<Type::uint32>( Type::uint32( col ), n_c > 1 ? n_c - 2 : 0 );
    const Type::uint32 r0 = std::min<Type::uint32>( Type::uint32( row ), n_r > 1 ? n_r - 2 : 0 );
    const Type::uint32 c1 = std::min<Type::uint32>( c0 + 1, n_c - 1 );
    const Type::uint32 r1 = std::min<Type::uint32>( r0 + 1, n_r - 1 );
    const double fc = col - double( c0 );
    const double fr = row - double( r0 );
    const PHOENIX::Type::complex top = grid[r0 * n_c + c0] * ( 1.0 - fc ) + grid[r0 * n_c + c1] * fc;
    const PHOENIX::Type::complex bottom = grid[r1 * n_c + c0] * ( 1.0 - fc ) + grid[r1 * n_c + c1] * fc;
    return top * ( 1.0 - fr ) + bottom * fr;
}

/**
 * @brief Radial profile of a generated term before charge and momentum phase are applied.
 * @param[in] T [Env::EnvType] Shape flags of the term.
 * @param[in] rx [PHOENIX::Type::real] X coordinate relative to the term centre.
 * @param[in] ry [PHOENIX::Type::real] Y coordinate relative to the term centre.
 * @param[in] wx [PHOENIX::Type::real] Width along x.
 * @param[in] wy [PHOENIX::Type::real] Width along y.
 * @param[in] p [PHOENIX::Type::real] Profile exponent.
 * @return [PHOENIX::Type::real] The profile value at the coordinate.
 */
inline PHOENIX::Type::real radialProfile( Env::EnvType T, PHOENIX::Type::real rx, PHOENIX::Type::real ry,
                                          PHOENIX::Type::real wx, PHOENIX::Type::real wy, PHOENIX::Type::real p ) {
    const PHOENIX::Type::real r2 = ( rx / wx ) * ( rx / wx ) + ( ry / wy ) * ( ry / wy );
    const PHOENIX::Type::real r = std::sqrt( r2 );
    PHOENIX::Type::real base_shape = 1.0;

    if ( T & Env::EnvType::Sech ) {
        base_shape = std::pow( 1.0 / std::cosh( r ), p );
    } else if ( T & Env::EnvType::Lorentz ) {
        base_shape = std::pow( 1.0 / ( 1.0 + r2 ), p );
    } else if ( T & Env::EnvType::Disk ) {
        base_shape = ( r <= 1.0 ) ? 1.0 : 0.0;
    } else if ( T & Env::EnvType::Parabola ) {
        base_shape = std::pow( std::max( PHOENIX::Type::real( 0.0 ), 1.0 - r2 ), p );
    } else if ( T & Env::EnvType::Sinc ) {
        const PHOENIX::Type::real s = ( r < 1e-12 ) ? 1.0 : std::sin( std::numbers::pi * r ) / ( std::numbers::pi * r );
        base_shape = std::pow( std::abs( s ), p );
    } else if ( T & Env::EnvType::Exp ) {
        base_shape = std::pow( std::exp( -r ), p );
    } else if ( T & Env::EnvType::Lattice ) {
        base_shape = std::cos( 2.0 * std::numbers::pi * rx / wx )
                   * std::cos( 2.0 * std::numbers::pi * ry / wy );
    } else if ( T & Env::EnvType::Cross ) {
        base_shape = std::pow( std::exp( -( std::abs( rx / wx ) + std::abs( ry / wy ) ) ), p );
    } else {
        const PHOENIX::Type::real exp_factor = 0.5 * r2;
        if ( T & Env::EnvType::OuterExponent )
            base_shape = std::pow( std::exp( -exp_factor ), p );
        else
            base_shape = std::exp( -std::pow( exp_factor, p ) );
    }
    if ( T & Env::EnvType::Ring )
        base_shape *= ( T & Env::EnvType::Gauss ) ? 0.5 * r2 : r2;
    return base_shape;
}

/**
 * @brief Combines one term's contribution into the accumulator according to its behaviour.
 * Precedence: replace, divide, multiply, subtract, add, max, min, average; no combine bit adds.
 * A term that seeds a cleared layer overwrites the accumulator regardless of its behaviour.
 * @param[in] b [Env::Behavior] Behaviour flags of the term.
 * @param[in] seeds_cleared_layer [bool] True for the first term of a layer evaluated with `clear`.
 * @param[in] contribution [const PHOENIX::Type::complex&] The term's value at this cell.
 * @param[in,out] acc [PHOENIX::Type::complex&] Accumulator for the cell.
 */
inline void combineContribution( Env::Behavior b, bool seeds_cleared_layer, const PHOENIX::Type::complex& contribution,
                                 PHOENIX::Type::complex& acc ) {
    if ( seeds_cleared_layer )
        acc = contribution;
    else if ( b & Env::Behavior::Replace )
        acc = contribution;
    else if ( b & Env::Behavior::Divide ) {
        if ( Math::abs2( contribution ) > 1e-30 )
            acc = acc / contribution;
    } else if ( b & Env::Behavior::Multiply )
        acc = acc * contribution;
    else if ( b & Env::Behavior::Subtract )
        acc = acc - contribution;
    else if ( b & Env::Behavior::Add )
        acc = acc + contribution;
    else if ( b & Env::Behavior::Max ) {
        if ( Math::abs2( contribution ) > Math::abs2( acc ) )
            acc = contribution;
    } else if ( b & Env::Behavior::Min ) {
        if ( Math::abs2( contribution ) < Math::abs2( acc ) )
            acc = contribution;
    } else if ( b & Env::Behavior::Average )
        acc = ( acc + contribution ) * PHOENIX::Type::complex( 0.5, 0.0 );
    else
        acc = acc + contribution;
}

}

}

void PHOENIX::Envelope::calculate( PHOENIX::Type::real* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask, bool clear, PHOENIX::Type::real t, bool fold_temporal ) {
    std::unique_ptr<PHOENIX::Type::complex[]> tmp_buffer = std::make_unique<PHOENIX::Type::complex[]>( dim.N_c * dim.N_r );
    calculate( tmp_buffer.get(), group, dim, default_value_if_no_mask, clear, t, fold_temporal );
#pragma omp parallel for
    for ( int i = 0; i < dim.N_c * dim.N_r; i++ ) {
        buffer[i] = Math::real( tmp_buffer[i] );
    }
}

void PHOENIX::Envelope::calculate( PHOENIX::Type::complex* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask, bool clear, PHOENIX::Type::real t, bool fold_temporal ) {
    std::vector<EnvelopeExpression> formulas( amp.size() );
    for ( std::size_t c = 0; c < amp.size() && c < expr.size(); ++c ) {
        std::string error;
        if ( !expr[c].empty() && !EnvelopeExpression::compile( expr[c], formulas[c], error ) )
            PHOENIX::print::error( "Envelope formula '" + expr[c] + "': " + error );
    }
    const Type::uint32 grid_N_c = dim.grid_N_c ? dim.grid_N_c : dim.N_c;
    const Type::uint32 grid_N_r = dim.grid_N_r ? dim.grid_N_r : dim.N_r;
    const double level_scale = std::ldexp( 1.0, -dim.level );
    std::string non_finite_formula;
    std::vector<char> seeds_buffer( amp.size(), 0 );
    for ( int c = 0; c < (int)amp.size(); c++ ) {
        if ( group >= 0 && ( c >= (int)group_identifier.size() || group_identifier[c] != group ) )
            continue;
        seeds_buffer[(std::size_t)c] = 1;
        break;
    }
#pragma omp parallel for schedule( static )
    for ( int row = 0; row < dim.N_r; row++ ) {
        for ( int col = 0; col < dim.N_c; col++ ) {
            int i = row * dim.N_c + col;
            if ( clear )
                buffer[i] = PHOENIX::Type::complex( 0.0, 0.0 );
            if ( dim.cell_gx && ( dim.cell_gx[i] < 0 || dim.cell_gy[i] < 0 ) )
                continue;
            const PHOENIX::Type::real node_col = dim.cell_gx ? ( dim.cell_gx[i] + 0.5 ) * level_scale - 0.5 : PHOENIX::Type::real( col );
            const PHOENIX::Type::real node_row = dim.cell_gx ? ( dim.cell_gy[i] + 0.5 ) * level_scale - 0.5 : PHOENIX::Type::real( row );
            bool has_been_set = false;
            for ( int c = 0; c < (int)amp.size(); c++ ) {
                if ( group >= 0 and group_identifier[c] != group )
                    continue;

                auto cx = -dim.L_x / 2.0 + dim.dx * node_col;
                auto cy = -dim.L_y / 2.0 + dim.dy * node_row;
                if ( type[c] & PHOENIX::Envelope::EnvType::Local ) {
                    cx = -1.0 + 2.0 * node_col / ( grid_N_c - 1 );
                    cy = -1.0 + 2.0 * node_row / ( grid_N_r - 1 );
                }
                has_been_set = true;

                PHOENIX::Type::real rx, ry;
                centeredCoordinates( *this, c, cx, cy, t, rx, ry );

                PHOENIX::Type::complex amplitude( amp[c], 0.0 );
                PHOENIX::Type::real    base_shape = 1.0;
                PHOENIX::Type::complex charge( 1.0, 0 );

                if ( c < (int)expr.size() && !expr[c].empty() ) {
                    const std::complex<double> f = formulas[(std::size_t)c].evaluate( -dim.L_x / 2.0 + dim.dx * node_col, -dim.L_y / 2.0 + dim.dy * node_row );
                    amplitude = PHOENIX::Type::complex( amp[c] * f.real(), amp[c] * f.imag() );
                    if ( !std::isfinite( f.real() ) || !std::isfinite( f.imag() ) ) {
#pragma omp critical( phoenix_envelope_formula )
                        if ( non_finite_formula.empty() )
                            non_finite_formula = expr[c];
                    }
                } else if ( cache[c] != nullptr ) {
                    amplitude = ( dim.cell_gx ? sampleBilinear( cache[c].get(), grid_N_c, grid_N_r, node_col, node_row ) : cache[c][i] ) * amp[c];
                } else {
                    const auto T = type[c];
                    base_shape = radialProfile( T, rx, ry, width_x[c], width_y[c], exponent[c] );
                    charge = Math::exp( PHOENIX::Type::complex( 0.0, m[c] * std::atan2( rx, ry ) ) );

                    if ( T & PHOENIX::Envelope::EnvType::Normalize )
                        amplitude = amplitude / Math::sqrt<PHOENIX::Type::real>( 2 * std::numbers::pi * width_x[c] * width_y[c] );
                }

                PHOENIX::Type::complex momentum_phase = Math::exp( PHOENIX::Type::complex( 0.0, k0_x[c] * rx + k0_y[c] * ry ) );

                const bool seeds_layer = seeds_buffer[(std::size_t)c] != 0;
                if ( ( behavior[c] & PHOENIX::Envelope::Behavior::Adaptive ) && !( seeds_layer && clear ) )
                    amplitude = amp[c] * buffer[i];
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Complex )
                    amplitude = PHOENIX::Type::complex( 0.0, Math::real( amplitude ) );

                PHOENIX::Type::complex contribution = amplitude * base_shape * charge * momentum_phase;

                if ( fold_temporal && isTemporalChain() ) {
                    PHOENIX::Type::complex temporal_factor( 1.0, 0.0 );
                    for ( int j = 0; j < (int)temporal.size(); j++ ) {
                        const int attached = ( j < (int)temporal_term.size() ) ? temporal_term[(std::size_t)j] : 0;
                        if ( attached == c )
                            temporal_factor *= temporalComponentValue( j, t );
                    }
                    contribution *= temporal_factor;
                }

                if ( behavior[c] & PHOENIX::Envelope::Behavior::Conjugate )
                    contribution = Math::conjugate( contribution );
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Real )
                    contribution = PHOENIX::Type::complex( Math::real( contribution ), 0.0 );
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Imag )
                    contribution = PHOENIX::Type::complex( 0.0, Math::imag( contribution ) );

                combineContribution( behavior[c], seeds_layer && clear, contribution, buffer[i] );
            }
            if ( not has_been_set && clear )
                buffer[i] = PHOENIX::Type::complex( default_value_if_no_mask, 0 );
        }
    }
    cache.clear();
    if ( !non_finite_formula.empty() )
        throw std::runtime_error( "Envelope formula '" + non_finite_formula + "' evaluates to a non-finite value (inf or nan) on the grid; "
                                  "check for overflow, e.g. exp() of a large argument." );
}

PHOENIX::Type::complex PHOENIX::Envelope::temporalComponentValue( int j, PHOENIX::Type::real t ) const {
    PHOENIX::Type::complex value( 1.0, 0.0 );
    if ( j < 0 || j >= (int)temporal.size() ) return value;
    if ( temporal[j] & PHOENIX::Envelope::Temporal::Constant ) {
        value = PHOENIX::Type::complex( 1.0, 0.0 );
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::Loaded ) {
        if ( j < (int)temporal_time_points.size() && temporal_time_points[(std::size_t)j].size() >= 3 ) {
            const auto& pts = temporal_time_points[(std::size_t)j];
            if ( !pts[0].empty() ) {
                if ( t > pts[0].back() ) {
                    value = PHOENIX::Type::complex( pts[1].back(), pts[2].back() );
                } else {
                    auto it = std::lower_bound( pts[0].begin(), pts[0].end(), t );
                    size_t index = std::min<size_t>( std::max<size_t>( 1, std::distance( pts[0].begin(), it ) ), pts[0].size() - 1 );
                    const auto t1 = pts[0][index - 1];
                    const auto t2 = pts[0][index];
                    const auto v1 = PHOENIX::Type::complex( pts[1][index - 1], pts[2][index - 1] );
                    const auto v2 = PHOENIX::Type::complex( pts[1][index], pts[2][index] );
                    value = v1 + ( v2 - v1 ) * ( t - t1 ) / ( t2 - t1 );
                }
            }
        }
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::IExp ) {
        value = gaussian_complex_oscillator( t, t0[j], sigma[j], freq[j] );
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::Cos ) {
        value = gaussian_oscillator( t, t0[j], sigma[j], freq[j] );
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::Gauss ) {
        value = gaussian_envelope( t, t0[j], sigma[j], freq[j] );
    }
    return value;
}

void PHOENIX::Envelope::updateTemporal( const PHOENIX::Type::real t ) {
    if ( chain_ ) {
        temporal_envelope.assign( (std::size_t)std::max( 1, layer_count_ ), PHOENIX::Type::complex( 1.0, 0.0 ) );
        if ( separable_ )
            for ( const int j : chain_factor_ ) temporal_envelope[0] *= temporalComponentValue( j, t );
        return;
    }
    if ( (int)temporal_envelope.size() != layer_count_ )
        temporal_envelope.assign( (std::size_t)layer_count_, PHOENIX::Type::complex( 0.0, 0.0 ) );
    else
        for ( auto& v : temporal_envelope ) v = PHOENIX::Type::complex( 0.0, 0.0 );

    for ( int j = 0; j < (int)temporal.size(); j++ ) {
        const int g = ( j < (int)temporal_layer.size() ) ? temporal_layer[(std::size_t)j] : 0;
        if ( g < 0 || g >= layer_count_ )
            continue;
        temporal_envelope[(std::size_t)g] += temporalComponentValue( j, t );
    }
}
