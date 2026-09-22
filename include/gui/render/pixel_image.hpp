#pragma once

#ifdef SFML_RENDER

/**
 * @file pixel_image.hpp
 * @brief A CPU-writable pixel grid backed by an SFML render texture.
 */

#include <cstring>
#include <memory>
#include <vector>
#include <SFML/Graphics.hpp>
#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief A CPU-writable pixel grid backed by an SFML render texture, displayable
 * inside ImGui. Used by the matrix panels and the envelope preview.
 */
struct PixelImage {
    std::unique_ptr<sf::RenderTexture> tex;    ///< GPU texture the pixels are uploaded to.
    std::vector<sf::Vertex>            pix;    ///< one vertex per pixel, carrying its color.
    int                                width  = 0; ///< image width in pixels.
    int                                height = 0; ///< image height in pixels.

    /** @brief Move-only: owns a unique_ptr<sf::RenderTexture>. Explicit for clarity. */
    PixelImage() = default;
    PixelImage( const PixelImage& ) = delete;
    PixelImage& operator=( const PixelImage& ) = delete;
    PixelImage( PixelImage&& ) noexcept = default;
    PixelImage& operator=( PixelImage&& ) noexcept = default;
    ~PixelImage() = default;

    /** @brief Whether the image has a live texture and a non-zero size. */
    [[nodiscard]] bool valid() const { return tex != nullptr && width > 0 && height > 0; }

    /** @brief (Re)allocate the texture and the vertex grid, one point per pixel. */
    void init( int w, int h ) {
        if ( w <= 0 || h <= 0 ) {
            tex = nullptr;
            pix.clear();
            width = height = 0;
            return;
        }
        width  = w;
        height = h;
        tex    = std::make_unique<sf::RenderTexture>();
        (void)tex->resize( { (unsigned)w, (unsigned)h } );
        pix.resize( (size_t)w * h );
        for ( int r = 0; r < h; r++ )
            for ( int c = 0; c < w; c++ )
                pix[r * w + c] = sf::Vertex( sf::Vector2f( c + 0.5f, r + 0.5f ), sf::Color::Black );
    }

    /** @brief Upload the vertex colors to the texture. */
    void upload() {
        if ( !valid() ) return;
        tex->clear( sf::Color::Black );
        tex->draw( pix.data(), (size_t)width * height, sf::PrimitiveType::Points );
        tex->display();
    }

    /** @brief ImTextureID encoding matches imgui-SFML's internal memcpy technique. */
    ImTextureID imguiTextureId() const {
        if ( !valid() ) return 0;
        const unsigned int gl_handle = tex->getTexture().getNativeHandle();
        ImTextureID        tex_id    = 0;
        std::memcpy( &tex_id, &gl_handle, sizeof( unsigned int ) );
        return tex_id;
    }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
