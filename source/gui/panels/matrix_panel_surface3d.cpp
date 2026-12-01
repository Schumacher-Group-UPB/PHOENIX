/**
 * @file matrix_panel_surface3d.cpp
 * @brief Samples a matrix at the panel's 3D subsample and plots it as a surface.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <mutex>
#include <vector>
#include "implot3d.h"
#include "implot3d_internal.h"
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/render/grid_sampling.hpp"

namespace PHOENIX::Gui {

void renderMatrixPanelSurface3D( GuiContext& ctx, MatrixPanel& p ) {
    const bool is_result = p.is_result;
    if ( is_result ) {
        if ( p.result_N_c <= 0 || p.result_N_r <= 0 ) return;
    } else {
        if ( !ctx.matrices.validIndex( p.selected ) ) return;
        const auto& desc = ctx.matrices[p.selected];
        if ( !desc.available ) return;
    }

    auto& sys = ctx.system();
    const int W = p.image.width, H = p.image.height;
    if ( W == 0 || H == 0 ) return;

    const double L_x = is_result ? (double)p.result_L_x : (double)sys.p.L_x;
    const double L_y = is_result ? (double)p.result_L_y : (double)sys.p.L_y;
    const bool is_cmplx = is_result ? p.result_is_complex
                                    : ctx.matrices[p.selected].isComplex();
    const bool matrix_is_phase = !is_result && ctx.matrices[p.selected].is_phase;

    int stride  = std::max( 1, p.subsample_3d );
    int cols_3d = ( W + stride - 1 ) / stride;
    int rows_3d = ( H + stride - 1 ) / stride;

    const size_t n3d = (size_t)rows_3d * cols_3d;
    std::vector<double> xs( n3d ), ys( n3d );

    const double dx_phys = L_x / W;
    const double dy_phys = L_y / H;
    for ( int ri = 0; ri < rows_3d; ri++ ) {
        for ( int ci = 0; ci < cols_3d; ci++ ) {
            xs[ri * cols_3d + ci] = cellCentre( ci * stride, dx_phys, L_x );
            ys[ri * cols_3d + ci] = cellCentre( ri * stride, dy_phys, L_y );
        }
    }

    const bool is_phase_mode = isPhase( p.display_mode );

    const MatrixPanel::Surface3DKey key{ p.selected, stride, (int)p.display_mode,
                                         p.log_scale, p.fft_shift, W, H };
    const bool use_frozen = p.frozen && key == p.surface3d_cache_key &&
                            p.frozen_zs.size() == (size_t)rows_3d * (size_t)cols_3d;

    std::vector<double> zs;
    double zmin = 0.0, zmax = 1.0;
    if ( use_frozen ) {
        zs   = p.frozen_zs;
        zmin = p.frozen_zmin;
        zmax = p.frozen_zmax;
    } else {
        zs.assign( (size_t)rows_3d * (size_t)cols_3d, 0.0 );

        const Type::complex* cdata = nullptr;
        const Type::real*    rdata = nullptr;
        if ( is_result ) {
            const std::size_t need = (std::size_t)W * (std::size_t)H;
            if ( is_cmplx ) {
                if ( p.result_complex.size() < need ) return;
                cdata = p.result_complex.data();
            } else {
                if ( p.result_real.size() < need ) return;
                rdata = p.result_real.data();
            }
        } else {
            const auto display_guard = ctx.solver_ctl.scopedDisplay();
            if ( !display_guard ) return;
            const auto& desc = ctx.matrices[p.selected];
            if ( is_cmplx && desc.complex_mat ) {
                const auto& hd = desc.complex_mat->getDisplayData();
                if ( hd.size() < (std::size_t)W * (std::size_t)H ) return;
                cdata = hd.data();
            } else if ( !is_cmplx && desc.real_mat ) {
                const auto& hd = desc.real_mat->getDisplayData();
                if ( hd.size() < (std::size_t)W * (std::size_t)H ) return;
                rdata = hd.data();
            } else {
                return;
            }
        }
        if ( !cdata && !rdata ) return;

        for ( int ri = 0; ri < rows_3d; ri++ ) {
            for ( int ci = 0; ci < cols_3d; ci++ ) {
                const int src = fftShiftIndex( std::min( ri * stride, H - 1 ), std::min( ci * stride, W - 1 ),
                                               W, H, p.fft_shift );
                const double raw = cdata ? complexComponent( cdata[src], p.display_mode )
                                         : (double)rdata[src];
                zs[ri * cols_3d + ci] = displayValue( raw, p.log_scale, is_phase_mode );
            }
        }

        const auto [zmin_c, zmax_c] = computeValueRange(
            n3d, [&]( size_t i ) { return zs[i]; },
            { is_phase_mode, p.use_manual_range, p.manual_min, p.manual_max, p.log_scale } );
        zmin = zmin_c;
        zmax = zmax_c;

        p.frozen_zs      = zs;
        p.frozen_cols_3d = cols_3d;
        p.frozen_rows_3d = rows_3d;
        p.frozen_zmin    = zmin;
        p.frozen_zmax    = zmax;
        p.surface3d_cache_key = key;
    }

    const int cmap_id = ctx.colormaps.implot3dColormap( p.colormap_idx, is_phase_mode || matrix_is_phase );
    ImPlot3DColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlot3DColormap>( cmap_id )
                                             : ImPlot3DColormap_Viridis;

    const ImVec2 plot_sz = ImGui::GetContentRegionAvail();
    ImPlot3D::PushColormap( cmap );
    if ( ImPlot3D::BeginPlot( "##surf3d", plot_sz ) ) {
        ImPlot3D::SetupAxes( "x (\xc2\xb5m)", "y (\xc2\xb5m)", "z" );
        if ( p.request_3d_reset ) {
            const double x_min = -0.5 * L_x;
            const double x_max =  0.5 * L_x;
            const double y_min = -0.5 * L_y;
            const double y_max =  0.5 * L_y;
            ImPlot3D::SetupAxisLimits( ImAxis3D_X, x_min, x_max, ImPlot3DCond_Always );
            ImPlot3D::SetupAxisLimits( ImAxis3D_Y, y_min, y_max, ImPlot3DCond_Always );
            if ( ImPlot3DPlot* plot = ImPlot3D::GetCurrentPlot() ) {
                plot->Axes[ImAxis3D_X].RangeCond = ImPlot3DCond_None;
                plot->Axes[ImAxis3D_Y].RangeCond = ImPlot3DCond_None;
                plot->Rotation      = plot->InitialRotation;
                plot->AnimationTime = 0.f;
                plot->RotationCond  = ImPlot3DCond_None;
            }
            p.request_3d_reset = false;
        }
        ImPlot3D::SetupAxisLimits( ImAxis3D_Z, zmin, zmax, ImPlot3DCond_Always );
        ImPlot3DSpec _s3d; _s3d.Flags = ImPlot3DSurfaceFlags_NoLines;
        ImPlot3D::PlotSurface( "##surface",
            xs.data(), ys.data(), zs.data(),
            cols_3d, rows_3d,
            zmin, zmax,
            _s3d );
        ImPlot3D::EndPlot();
    }
    ImPlot3D::PopColormap();
}

}

#endif
