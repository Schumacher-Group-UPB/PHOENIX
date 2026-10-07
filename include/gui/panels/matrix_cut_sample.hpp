#pragma once

#ifdef SFML_RENDER

/**
 * @file matrix_cut_sample.hpp
 * @brief Shared 1D line-cut sampling for GUI matrix panels.
 *
 * Factored out so the line-cut view and the matrix 2D view's line-preview inset
 * sample a cut with the exact same rules: a result panel reads its retained
 * buffer, a live panel reads the matrix host mirror under the display lock,
 * fft_shift is undone, and complex/real components are extracted identically.
 */

#include <algorithm>
#include <cstddef>
#include <vector>
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/panels/matrix_panel_state.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

/** @brief One sampled line cut: per-point components plus the physical length. */
struct CutSamples {
    std::vector<float> abs_v, re_v, im_v, arg_v; ///< |z|, Re, Im, arg per point
    double L_along    = 0.0;                     ///< physical length along the cut
    bool   is_complex = false;                   ///< whether the source is complex
};

/**
 * @brief Sample the line cut at @p index along @p axis (0 = fixed column / vary
 * row → abscissa y; 1 = fixed row / vary column → abscissa x) from the panel's
 * source. Returns false when the panel has no sampleable data. Fills @p out on
 * success.
 */
inline bool sampleCutInto( GuiContext& ctx, const MatrixPanel& p, int axis, int index,
                           CutSamples& out ) {
    auto& sys = ctx.system();

    const bool is_result = p.is_result;
    const int  N_c       = is_result ? p.result_N_c : (int)sys.p.N_c;
    const int  N_r       = is_result ? p.result_N_r : (int)sys.p.N_r;
    if ( N_c <= 0 || N_r <= 0 ) return false;

    axis  = ( axis == 0 ) ? 0 : 1;
    index = std::clamp( index, 0, ( axis == 0 ? N_c : N_r ) - 1 );
    const int slice_len = ( axis == 0 ) ? N_r : N_c;
    if ( slice_len <= 0 ) return false;

    bool is_cmplx = false;
    if ( is_result ) {
        is_cmplx = p.result_is_complex;
    } else {
        if ( !ctx.matrices.validIndex( p.selected ) ) return false;
        is_cmplx = ctx.matrices[p.selected].isComplex();
    }

    out.abs_v.assign( (std::size_t)slice_len, 0.f );
    out.re_v.assign( (std::size_t)slice_len, 0.f );
    out.im_v.assign( (std::size_t)slice_len, 0.f );
    out.arg_v.assign( (std::size_t)slice_len, 0.f );
    out.is_complex = is_cmplx;
    out.L_along    = is_result ? (double)( axis == 0 ? p.result_L_y : p.result_L_x )
                               : (double)( axis == 0 ? sys.p.L_y : sys.p.L_x );

    const auto fill = [&]( const Type::complex* cdata, const Type::real* rdata ) {
        for ( int i = 0; i < slice_len; i++ ) {
            // axis==0: fixed column (X), vary row  -> data[row * N_c + col]
            // axis==1: fixed row   (Y), vary col  -> data[row * N_c + col]
            int si = i, scol = index, srow = index;
            if ( p.fft_shift ) {
                si   = fftShiftCoord( i, slice_len, true );
                scol = fftShiftCoord( index, N_c, true );
                srow = fftShiftCoord( index, N_r, true );
            }
            const int didx = ( axis == 0 ) ? ( si * N_c + scol ) : ( srow * N_c + si );
            if ( cdata ) {
                out.abs_v[i] = (float)Math::sqrt( Math::abs2( cdata[didx] ) );
                out.re_v[i]  = (float)Math::real( cdata[didx] );
                out.im_v[i]  = (float)Math::imag( cdata[didx] );
                out.arg_v[i] = (float)Math::arg( cdata[didx] );
            } else {
                out.abs_v[i] = (float)rdata[didx];
                out.re_v[i]  = (float)rdata[didx];
                out.im_v[i]  = 0.f;
                out.arg_v[i] = 0.f;
            }
        }
    };

    const std::size_t need = (std::size_t)N_c * (std::size_t)N_r;
    if ( is_result ) {
        // Retained data: no display lock, nothing is writing it any more.
        if ( is_cmplx ) {
            if ( p.result_complex.size() < need ) return false;
            fill( p.result_complex.data(), nullptr );
        } else {
            if ( p.result_real.size() < need ) return false;
            fill( nullptr, p.result_real.data() );
        }
    } else {
        // Host data is written by the solver thread under display_mutex.
        auto lock = ctx.solver_ctl.displayLock();
        const auto& desc = ctx.matrices[p.selected];
        if ( is_cmplx && desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getDisplayData();
            if ( hd.size() < need ) return false;
            fill( hd.data(), nullptr );
        } else if ( !is_cmplx && desc.real_mat ) {
            const auto& hd = desc.real_mat->getDisplayData();
            if ( hd.size() < need ) return false;
            fill( nullptr, hd.data() );
        } else {
            return false;
        }
    }
    return true;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
