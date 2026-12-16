#pragma once

#ifdef SFML_RENDER

/**
 * @file pixel_image.hpp
 * @brief A CPU-writable RGBA grid backed by an SFML texture.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <SFML/Graphics.hpp>
#include "imgui.h"

namespace PHOENIX::Gui {

/**
 * @brief A CPU-writable pixel grid backed by an SFML texture, displayable in ImGui.
 *
 * Used by the matrix panels, the envelope preview and the snapshot comparison
 * window. `width`/`height` are the source-grid dimensions every panel's UV,
 * hit-test and overlay math is expressed in, while `tex_w`/`tex_h` are the sampled
 * dimensions actually uploaded: one texel covers `stride`x`stride` source cells, so
 * display-side subsampling is real and the blit writes only the sampled pixels.
 * Upload is a single `sf::Texture::update()` with 4 bytes per texel, rather than a
 * point cloud of one vertex per source pixel, which at 4096² was 200 MB of vertex
 * data per upload.
 */
struct PixelImage {
    std::unique_ptr<sf::Texture> tex;    ///< GPU texture the pixels are uploaded to.
    std::vector<std::uint8_t>    pixels; ///< RGBA texels, tex_w*tex_h*4 bytes.
    int                          width  = 0; ///< SOURCE grid width (columns).
    int                          height = 0; ///< SOURCE grid height (rows).
    int                          tex_w  = 0; ///< sampled texture width.
    int                          tex_h  = 0; ///< sampled texture height.
    int                          stride = 1; ///< source cells covered by one texel.

    /**
     * @brief Move-only: owns a unique_ptr<sf::Texture>. Explicit for clarity.
     */
    PixelImage() = default;
    /**
     * @brief Move-only: owns a unique_ptr<sf::Texture>. Explicit for clarity.
     */
    PixelImage( const PixelImage& ) = delete;
    /**
     * @brief Move-only: owns a unique_ptr<sf::Texture>. Explicit for clarity.
     */
    PixelImage& operator=( const PixelImage& ) = delete;
    /**
     * @brief Move-only: owns a unique_ptr<sf::Texture>. Explicit for clarity.
     */
    PixelImage( PixelImage&& ) noexcept = default;
    /**
     * @brief Move-only: owns a unique_ptr<sf::Texture>. Explicit for clarity.
     * @return [PixelImage&] Reference to this image.
     */
    PixelImage& operator=( PixelImage&& ) noexcept = default;
    /**
     * @brief Move-only: owns a unique_ptr<sf::Texture>. Explicit for clarity.
     */
    ~PixelImage() = default;

    /**
     * @brief Whether the image has a live texture and a non-zero sampled size.
     * @return [bool] True when the texture exists and both sampled dimensions are positive.
     */
    [[nodiscard]] bool valid() const { return tex != nullptr && tex_w > 0 && tex_h > 0; }

    /**
     * @brief (Re)allocates the texture for a source grid of @p w x @p h sampled
     *        with @p s.
     *
     * `width`/`height` keep the source dimensions; only the texture shrinks, to
     * `ceil(w/s)` x `ceil(h/s)`. Pass the same stride a blit will use so pixelBlit()
     * never reallocates behind the caller's back.
     * The background is opaque black, so texels the blit never samples — the ragged
     * last block of a non-dividing grid — read as empty rather than transparent, and
     * nearest-neighbour magnification makes each texel one flat block of cells.
     * @param[in] w [int] Source grid width in cells; non-positive clears the texture.
     * @param[in] h [int] Source grid height in cells; non-positive clears the texture.
     * @param[in] s [int] Sampling stride, clamped to at least 1.
     */
    void init( int w, int h, int s = 1 ) {
        stride = std::max( 1, s );
        if ( w <= 0 || h <= 0 ) {
            tex = nullptr;
            pixels.clear();
            width = height = tex_w = tex_h = 0;
            return;
        }
        width = w;
        height = h;
        tex_w = ( w + stride - 1 ) / stride;
        tex_h = ( h + stride - 1 ) / stride;

        pixels.assign( (size_t)tex_w * (size_t)tex_h * 4u, 0u );
        for ( size_t i = 3; i < pixels.size(); i += 4 ) pixels[i] = 255u;

        tex = std::make_unique<sf::Texture>();
        (void)tex->resize( { (unsigned)tex_w, (unsigned)tex_h } );
        tex->setSmooth( false );
    }

    /**
     * @brief Write one texel (index in the sampled grid, row-major tex_w wide).
     * @param[in] i [int] Texel index in the sampled grid, row-major.
     * @param[in] r [int] Red, 0 to 255.
     * @param[in] g [int] Green, 0 to 255.
     * @param[in] b [int] Blue, 0 to 255.
     */
    void setColor( int i, int r, int g, int b ) {
        const size_t off = (size_t)i * 4u;
        if ( i < 0 || off + 3 >= pixels.size() ) return;
        pixels[off + 0] = (std::uint8_t)std::clamp( r, 0, 255 );
        pixels[off + 1] = (std::uint8_t)std::clamp( g, 0, 255 );
        pixels[off + 2] = (std::uint8_t)std::clamp( b, 0, 255 );
        pixels[off + 3] = 255u;
    }

    /**
     * @brief Upload the RGBA texels to the texture (one transfer).
     */
    void upload() {
        if ( !valid() ) return;
        tex->update( pixels.data() );
    }

    /**
     * @brief ImTextureID encoding matches imgui-SFML's internal memcpy technique.
     * @return [ImTextureID] Texture id for ImGui, or 0 when the image is not valid.
     */
    ImTextureID imguiTextureId() const {
        if ( !valid() ) return 0;
        const unsigned int gl_handle = tex->getNativeHandle();
        ImTextureID        tex_id    = 0;
        std::memcpy( &tex_id, &gl_handle, sizeof( unsigned int ) );
        return tex_id;
    }
};

}

#endif
