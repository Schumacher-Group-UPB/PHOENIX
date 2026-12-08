/**
 * @file kernel_key.cpp
 * @brief Renders a KernelKey as its deterministic cache-selector string.
 *
 * The string is hashed into the kernel's entry name and the disk-cache key, so the field order and
 * every text tag here are part of the cache identity.
 */

#include "backend/kernel_key.hpp"

#include "dsl/kernel_format.hpp"

#include <cstdio>

namespace PHOENIX {

namespace {

/**
 * @brief Single-letter tag for the element family, used in cache keys.
 * @param[in] e [KernelElem] The element type.
 * @return [const char*] "r" for real, "c" for complex.
 */
const char* elemText( KernelElem e ) {
    return e == KernelElem::Real ? "r" : "c";
}

/**
 * @brief Single-letter tag for the reduce map, used in cache keys.
 * @param[in] m [KernelReduceMap] The pre-reduction map.
 * @return [const char*] "a", "m", "r", "i" or "s" for Abs2, Abs, Re, Im and Sum.
 */
const char* mapText( KernelReduceMap m ) {
    switch ( m ) {
        case KernelReduceMap::Abs2: return "a";
        case KernelReduceMap::Abs:  return "m";
        case KernelReduceMap::Re:   return "r";
        case KernelReduceMap::Im:   return "i";
        case KernelReduceMap::Sum:  break;
    }
    return "s";
}

}

const char* kernelFamilyName( KernelFamily family ) {
    switch ( family ) {
        case KernelFamily::Physics: return "gp_scalar";
        case KernelFamily::SumToInput: return "sum_to_input";
        case KernelFamily::AddToInput: return "add_to_input";
        case KernelFamily::Error: return "sum_to_error";
        case KernelFamily::LinearFourier: return "gp_scalar_linear_fourier";
        case KernelFamily::Nonlinear: return "gp_scalar_nonlinear";
        case KernelFamily::Independent: return "gp_scalar_independent";
        case KernelFamily::FftMask: return "fft_mask";
        case KernelFamily::FftShift: return "fft_shift";
        case KernelFamily::HaloSync: return "halo_sync";
        case KernelFamily::HaloToSubgrid: return "halo_to_subgrid";
        case KernelFamily::HaloToFull: return "halo_to_full";
        case KernelFamily::ReduceBlocks: return "reduce_blocks";
        case KernelFamily::ReduceFinish: return "reduce_finish";
        case KernelFamily::ReduceExtremaBlocks: return "reduce_extrema_blocks";
        case KernelFamily::ReduceExtremaFinish: return "reduce_extrema_finish";
        case KernelFamily::ReduceStatsBlocks: return "reduce_stats_blocks";
        case KernelFamily::ReduceStatsFinish: return "reduce_stats_finish";
        case KernelFamily::RngGaussian: return "rng_gaussian";
        case KernelFamily::RngUniform: return "rng_uniform";
        case KernelFamily::NoiseConvolve: return "noise_convolve";
        case KernelFamily::NoiseScale: return "noise_scale";
        case KernelFamily::BandwidthProbe: return "bandwidth_probe";
        case KernelFamily::FusedRK: return "fused_rk";
        case KernelFamily::Gather: return "gather";
        case KernelFamily::EnvelopeFill: return "envelope_fill";
        case KernelFamily::SpectralExtend: return "spectral_extend";
        case KernelFamily::LevelTransfer: return "level_transfer";
    }
    return "kernel";
}

std::string kernelLiteral( double value ) {
    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%.17g", value );
    return buf;
}

std::string kernelWideLiteral( double value ) {
    return DSL::doubleLiteral( value );
}

const char* kernelFlagText( bool value ) {
    return value ? "1" : "0";
}

std::string KernelKey::cacheKey() const {
    std::string s = std::string( kernelFamilyName( family ) );
    s += "|s" + std::to_string( stage );
    s += "|ch" + std::to_string( ch );
    s += "|w" + kernelLiteral( w );
    s += "|c" + std::string( kernelFlagText( complex_dt ) );
    s += "|rst" + std::string( kernelFlagText( reset ) );
    s += "|nc" + std::to_string( components );
    s += "|e" + std::string( elemText( elem ) );
    s += "|m" + std::string( mapText( map ) );
    s += "|a" + std::to_string( axis );
    s += "|n" + std::to_string( n );
    s += "|rc" + std::to_string( reduce_cols ) + "," + std::to_string( reduce_stride );
    s += "|gg" + std::to_string( gather_x0 ) + "," + std::to_string( gather_y0 ) + ","
         + std::to_string( gather_sx ) + "," + std::to_string( gather_sy ) + ","
         + std::to_string( gather_out_w ) + "," + std::to_string( gather_full_w );
    s += "|g" + std::to_string( grid.full_cols ) + "," + std::to_string( grid.full_rows ) + ","
         + std::to_string( grid.subgrids_columns ) + "," + std::to_string( grid.subgrids_rows ) + ","
         + std::to_string( grid.subgrid_cols ) + "," + std::to_string( grid.subgrid_rows ) + ","
         + std::to_string( grid.halo );
    s += "|wt:";
    for ( std::size_t i = 0; i < weights.size(); ++i ) {
        if ( i ) s += ',';
        s += kernelLiteral( weights[i] );
    }
    if ( !hook_target.empty() ) s += "|h:" + hook_target;
    if ( !env_fill_slot.empty() ) s += "|ef:" + env_fill_slot;
    if ( halo_walls_only ) s += "|hw";
    if ( family == KernelFamily::LevelTransfer )
        s += "|lt" + std::to_string( int( transfer_mode ) ) + "," + std::to_string( transfer_taps ) + "," + std::to_string( transfer_zeros ) + ","
             + std::to_string( transfer_interps );
    if ( family == KernelFamily::FusedRK ) {
        s += "|ft" + std::to_string( fused_tile_c ) + "," + std::to_string( fused_tile_r );
        if ( fused_wall_edges != 0 ) s += "|fw" + std::to_string( fused_wall_edges );
        s += "|fp:";
        for ( const StageAction& a : fused_plan.actions ) {
            s += std::to_string( static_cast<int>( a.verb ) ) + "/" + std::to_string( a.index ) + "/"
                 + kernelLiteral( a.w ) + "/" + std::to_string( static_cast<int>( a.role ) ) + "/";
            for ( std::size_t i = 0; i < a.weights.size(); ++i ) {
                if ( i ) s += ',';
                s += kernelLiteral( a.weights[i] );
            }
            s += ';';
        }
    }
    if ( level != 0 ) s += "|L" + std::to_string( level );
    return s;
}

}
