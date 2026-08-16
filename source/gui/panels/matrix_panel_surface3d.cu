#ifdef SFML_RENDER

#include <algorithm>
#include <vector>
#include "implot3d.h"
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

void renderMatrixPanelSurface3D( GuiContext& ctx, MatrixPanel& p ) {
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    const auto& desc = ctx.matrices[p.selected];
    if ( !desc.available ) return;

    auto& sys = ctx.solver.system;
    const int W = p.image.width, H = p.image.height;
    if ( W == 0 || H == 0 ) return;

    int stride  = std::max( 1, p.subsample_3d );
    int cols_3d = ( W + stride - 1 ) / stride;
    int rows_3d = ( H + stride - 1 ) / stride;

    // PlotSurface requires xs, ys, zs to all be flat arrays of length x_count*y_count.
    // Build full 2D coordinate grids (not 1D axes).
    const size_t n3d = (size_t)rows_3d * cols_3d;
    std::vector<double> xs( n3d ), ys( n3d ), zs( n3d );

    const double dx_phys = (double)sys.p.L_x / W;
    const double dy_phys = (double)sys.p.L_y / H;
    for ( int ri = 0; ri < rows_3d; ri++ ) {
        for ( int ci = 0; ci < cols_3d; ci++ ) {
            xs[ri * cols_3d + ci] = ( ci * stride + 0.5 ) * dx_phys - 0.5 * (double)sys.p.L_x;
            ys[ri * cols_3d + ci] = ( ri * stride + 0.5 ) * dy_phys - 0.5 * (double)sys.p.L_y;
        }
    }

    const bool is_phase_mode = isPhase( p.display_mode );

    // Compute display values using the same transforms as the 2D blit. The host
    // data is written by the solver thread under display_mutex — the blit
    // releasing its lock does not make a later read safe, so take the lock here.
    {
        auto lock = ctx.solver_ctl.displayLock();
        const bool is_complex = desc.isComplex();
        const Type::complex* cdata = is_complex && desc.complex_mat ? desc.complex_mat->getHostData().data() : nullptr;
        const Type::real*    rdata = ( !is_complex && desc.real_mat ) ? desc.real_mat->getHostData().data() : nullptr;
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
    }

    // Apply manual range or auto-scale
    const auto [zmin, zmax] = computeValueRange(
        n3d, [&]( size_t i ) { return zs[i]; },
        { is_phase_mode, p.use_manual_range, p.manual_min, p.manual_max, p.log_scale } );

    // Map the panel colormap index to a registered implot3d colormap.
    // colormap_idx < 0 means "auto": vik (index 0) for amplitude, viko (index 1) for phase.
    const int cmap_id = ctx.colormaps.implot3dColormap( p.colormap_idx, is_phase_mode || desc.is_phase );
    ImPlot3DColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlot3DColormap>( cmap_id )
                                             : ImPlot3DColormap_Viridis; // fallback if not yet registered

    const ImVec2 plot_sz = ImGui::GetContentRegionAvail();
    ImPlot3D::PushColormap( cmap );
    if ( ImPlot3D::BeginPlot( "##surf3d", plot_sz ) ) {
        ImPlot3D::SetupAxes( "x (µm)", "y (µm)", "z" );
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
