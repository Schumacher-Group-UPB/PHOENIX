#ifdef SFML_RENDER

#include "gui/core/colormap_store.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include "imgui.h"
#include "implot.h"
#include "implot3d.h"

#include "resources/vik.hpp"
#include "resources/viko.hpp"
#include "resources/viridis.hpp"
#include "resources/plasma.hpp"
#include "resources/inferno.hpp"
#include "resources/magma.hpp"
#include "resources/hot.hpp"
#include "resources/turbo_cmap.hpp"
#include "resources/grayscale.hpp"

namespace PHOENIX::Gui {

// The "auto" colormap defaults: index 0 = vik (amplitude), 1 = viko (phase).
// Single definition used by resolve() and the plot-library id mapping so a
// reorder of build() can never silently break auto.
constexpr int kAutoAmplitude = 0;
constexpr int kAutoPhase     = 1;

void ColormapStore::build() {
    auto add = [&]( const char* name, const auto& data ) {
        Entry e;
        e.name = name;
        e.palette.readColorPaletteFromMemory( data );
        e.palette.initColors();
        entries_.push_back( std::move( e ) );
    };
    add( "vik",       Misc::Resources::cmap_vik );       // index 0 - default amplitude
    add( "viko",      Misc::Resources::cmap_viko );      // index 1 - default phase
    add( "viridis",   Misc::Resources::cmap_viridis );
    add( "plasma",    Misc::Resources::cmap_plasma );
    add( "inferno",   Misc::Resources::cmap_inferno );
    add( "magma",     Misc::Resources::cmap_magma );
    add( "hot",       Misc::Resources::cmap_hot );
    add( "turbo",     Misc::Resources::cmap_turbo );
    add( "grayscale", Misc::Resources::cmap_grayscale );
}

void ColormapStore::registerWithPlotLibs() {
    // Both plot libraries take the same (name, colors, count, qualitative)
    // arguments — sample each palette once and feed both via a callback.
    constexpr int kSamples = 256;
    auto registerAll = [&]( auto&& addColormap ) {
        std::vector<ImVec4> cols;
        cols.reserve( kSamples );
        for ( const auto& e : entries_ ) {
            cols.clear();
            const int n = (int)e.palette.output_colors.size();
            if ( n < 1 ) continue; // skip a malformed/empty palette
            for ( int k = 0; k < kSamples; k++ ) {
                const int idx = std::clamp(
                    (int)std::round( (double)k / ( kSamples - 1 ) * ( n - 1 ) ),
                    0, n - 1 );
                const auto& c = e.palette.output_colors[idx];
                cols.push_back( { c.r / 255.f, c.g / 255.f, c.b / 255.f, 1.f } );
            }
            addColormap( e.name.c_str(), cols.data(), kSamples );
        }
    };

    // Called once per render surface (each has its own plot contexts, and
    // colormap ids are per-context). Every context starts from the same set of
    // builtins and registers the same palettes in the same order, so the base
    // indices are identical everywhere and a single stored value stays valid.
    const int implot3d_base = ImPlot3D::GetColormapCount();
    const int implot_base   = ImPlot::GetColormapCount();
    assert( ( implot3d_base_ < 0 || implot3d_base_ == implot3d_base ) &&
            ( implot_base_ < 0 || implot_base_ == implot_base ) &&
            "colormap base index differs between plot contexts" );
    implot3d_base_ = implot3d_base;
    implot_base_   = implot_base;

    registerAll( []( const char* name, const ImVec4* cols, int n ) {
        ImPlot3D::AddColormap( name, cols, n, false );
    } );
    registerAll( []( const char* name, const ImVec4* cols, int n ) {
        ImPlot::AddColormap( name, cols, n, false );
    } );
}

ColorPalette& ColormapStore::resolve( int colormap_idx, bool is_phase ) {
    if ( colormap_idx < 0 || colormap_idx >= count() )
        return entries_[is_phase ? kAutoPhase : kAutoAmplitude].palette;
    return entries_[colormap_idx].palette;
}

int ColormapStore::implotColormap( int colormap_idx ) const {
    if ( implot_base_ < 0 || count() == 0 ) return -1;
    const int cm = ( colormap_idx < 0 ) ? kAutoAmplitude : std::clamp( colormap_idx, 0, count() - 1 );
    return implot_base_ + cm;
}

int ColormapStore::implot3dColormap( int colormap_idx, bool is_phase ) const {
    if ( implot3d_base_ < 0 || count() == 0 ) return -1;
    int cm = colormap_idx;
    if ( cm < 0 ) cm = is_phase ? kAutoPhase : kAutoAmplitude;
    cm = std::clamp( cm, 0, count() - 1 );
    return implot3d_base_ + cm;
}

bool ColormapStore::combo( const char* id, int& colormap_idx ) const {
    bool changed = false;
    const char* preview = ( colormap_idx < 0 || colormap_idx >= count() )
        ? "auto" : entries_[colormap_idx].name.c_str();
    if ( ImGui::BeginCombo( id, preview ) ) {
        if ( ImGui::Selectable( "auto", colormap_idx < 0 ) ) { colormap_idx = -1; changed = true; }
        if ( colormap_idx < 0 ) ImGui::SetItemDefaultFocus();
        for ( int i = 0; i < count(); i++ ) {
            bool sel = ( colormap_idx == i );
            if ( ImGui::Selectable( entries_[i].name.c_str(), sel ) ) { colormap_idx = i; changed = true; }
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Select colormap ('auto' picks vik for amplitude, viko for phase)" );
    return changed;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
