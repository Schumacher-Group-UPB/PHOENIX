#ifdef SFML_RENDER

#include "gui/windows/snapshot_preview_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/colormap_store.hpp"

namespace PHOENIX::Gui {

namespace {
// Downsample factor so the preview stays small regardless of grid size.
constexpr int kPreviewSize = 160;
} // namespace

void SnapshotPreviewWindow::rebuildPreview( GuiContext& ctx ) {
    preview_dirty_ = false;
    preview_index_ = snapshot_index;
    if ( snapshot_index < 0 || snapshot_index >= (int)ctx.snapshots.snapshots.size() )
        return;

    auto& s = ctx.snapshots.snapshots[snapshot_index];
    // Preview the first captured state component (the primary wavefunction).
    const Type::host_vector<Type::complex>* wf = nullptr;
    for ( const auto& [name, v] : s.states )
        if ( !v.empty() ) { wf = &v; break; }
    if ( !wf )
        return; // disk-only not yet loaded; nothing to show

    const int W = kPreviewSize, H = kPreviewSize;
    preview_.init( W, H );

    // Downsample the field abs2 into the preview pixels.
    const size_t Nc = ctx.system().p.N_c;
    const size_t Nr = ctx.system().p.N_r;
    if ( Nc == 0 || Nr == 0 ) return;
    // The snapshot may have been captured on a different grid — never index
    // beyond the loaded data.
    if ( wf->size() < Nc * Nr ) return;

    // Value at the preview texel (r, c) for the current mode.
    const auto sampleValue = [&]( int r, int c ) -> double {
        const size_t sr = std::min( (size_t)( (double)r * Nr / H ), Nr - 1 );
        const size_t sc = std::min( (size_t)( (double)c * Nc / W ), Nc - 1 );
        const auto&   z = (*wf)[sr * Nc + sc];
        if      ( preview_mode_ == 1 ) return (double)Math::real( z );
        else if ( preview_mode_ == 2 ) return (double)Math::imag( z );
        else                           return (double)Math::abs2( z );
    };

    // Determine value range from the (downsampled) data.
    double vmin = 1e30, vmax = -1e30;
    for ( int r = 0; r < H; r++ ) {
        for ( int c = 0; c < W; c++ ) {
            const double v = sampleValue( r, c );
            vmin = std::min( vmin, v );
            vmax = std::max( vmax, v );
        }
    }
    const double range = vmax - vmin;
    const double scale = ( range > 1e-30 && std::isfinite( range ) ) ? 1.0 / range : 0.0;

    ColorPalette& cp = ctx.colormaps.resolve( colormap_idx_, /*is_phase=*/false );
    for ( int r = 0; r < H; r++ ) {
        for ( int c = 0; c < W; c++ ) {
            const double t = ( sampleValue( r, c ) - vmin ) * scale;
            auto& col = cp.getColor( t );
            preview_.pix[r * W + c] = sf::Vertex( sf::Vector2f( c + 0.5f, r + 0.5f ),
                                                  sf::Color( col.r, col.g, col.b ) );
        }
    }
    preview_.upload();
}

void SnapshotPreviewWindow::render( GuiContext& ctx ) {
    if ( !open ) return;
    if ( snapshot_index < 0 || snapshot_index >= (int)ctx.snapshots.snapshots.size() ) {
        open = false;
        return;
    }

    auto& s = ctx.snapshots.snapshots[snapshot_index];

    ImGui::SetNextWindowSize( ImVec2( 480, 460 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Snapshot Preview##snapprev", &open ) ) {
        endWindow();
        return;
    }

    ImGui::TextUnformatted( s.label.c_str() );
    ImGui::SameLine();
    ImGui::TextDisabled( "t = %.4g ps", (double)s.time );
    ImGui::Separator();

    {
        static const char* modes[] = { "Abs\xC2\xB2", "Real", "Imag" };
        int mode = preview_mode_;
        if ( ImGui::Combo( "##snaprev_mode", &mode, modes, 3 ) ) {
            preview_mode_  = mode;
            preview_dirty_ = true;
        }
        ImGui::SameLine();
        if ( ctx.colormaps.combo( "##snaprev_cmap", colormap_idx_ ) )
            preview_dirty_ = true;
        ImGui::SameLine();
        if ( ImGui::Button( "Refresh##snaprev" ) )
            preview_dirty_ = true;
    }

    bool has_data = false;
    for ( const auto& [name, v] : s.states )
        if ( !v.empty() ) { has_data = true; break; }
    if ( !has_data ) {
        ImGui::TextWrapped( "Snapshot has no RAM matrix data (disk-only, not loaded). "
                            "Restore it first, or it will load on restore." );
    } else {
        if ( preview_dirty_ || preview_index_ != snapshot_index )
            rebuildPreview( ctx );
        if ( preview_.valid() )
            ImGui::Image( preview_.imguiTextureId(), ImVec2( 300, 300 ) );
    }

    ImGui::Separator();

    if ( ImGui::CollapsingHeader( "Parameters", ImGuiTreeNodeFlags_DefaultOpen ) ) {
        if ( ImGui::BeginTable( "##snaprev_params", 2,
                                ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg ) ) {
            ImGui::TableSetupColumn( "Parameter", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableSetupColumn( "Value", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableHeadersRow();
            for ( const auto& d : ParameterRegistry::all() ) {
                if ( !d.runtime_updatable ) continue;
                // General keys carry a KernelParameters field; system parameters
                // are captured by name from the system-value store.
                char buf[64];
                if ( d.kernel_member ) {
                    snprintf( buf, sizeof( buf ), "%.6g", (double)( s.params.*( d.kernel_member ) ) );
                } else if ( d.system_scoped && d.cli_key ) {
                    const auto it = s.system_values.find( d.cli_key );
                    if ( it == s.system_values.end() ) continue;
                    if ( const auto* r = std::get_if<Type::real>( &it->second ) )
                        snprintf( buf, sizeof( buf ), "%.6g", (double)*r );
                    else
                        snprintf( buf, sizeof( buf ), "%s", paramValueToString( it->second ).c_str() );
                } else {
                    continue; // not captured in the snapshot
                }
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::TextUnformatted( d.display_name );
                ImGui::TableSetColumnIndex( 1 );
                ImGui::TextUnformatted( buf );
            }
            ImGui::EndTable();
        }
    }

    if ( ImGui::CollapsingHeader( "Envelopes", ImGuiTreeNodeFlags_DefaultOpen ) ) {
        for ( const auto& [key, run] : s.envelopes ) {
            int spatial = 0;
            for ( char c : run ) if ( c == '\n' ) spatial++;
            ImGui::TextUnformatted( key.c_str() );
            ImGui::SameLine();
            ImGui::TextDisabled( "%d component(s)", spatial );
        }
        if ( s.envelopes.empty() )
            ImGui::TextDisabled( "(no envelopes captured)" );
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
