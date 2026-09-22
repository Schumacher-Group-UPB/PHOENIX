#pragma once

/**
 * @file fft.hpp
 * @brief Host-side FFT primitives (PHOENIX::Compute::Host::FFT).
 *
 * Backed by FFTW (see cmake/fftw.cmake) and usable from every PHOENIX build —
 * the solver's CPU SSFM path and the GUI's spectral analysis both go through
 * this interface. The surface is deliberately small and backend-agnostic so
 * another host implementation can replace FFTW behind the same names.
 *
 * The two precision overloads map to the fftw_* (double) and fftwf_* (single)
 * symbol sets; std::complex<T> buffers are bit-compatible with the FFTW complex
 * types and are passed by reinterpret-cast.
 */

#include <complex>

namespace PHOENIX::Compute::Host::FFT {

/** @brief Transform direction. */
enum class Direction {
    forward, ///< forward transform.
    inverse, ///< inverse transform.
};

/**
 * @brief RAII wrapper owning an FFTW plan. Move-only; the plan is destroyed on
 * destruction. Execution uses FFTW's new-array execute so a cached plan can
 * run on freshly allocated buffers.
 */
class Plan {
   public:
    /** @brief Construct an empty (unplanned) handle. */
    Plan() = default;
    /** @brief Move-construct, taking ownership of @p other's plan. */
    Plan( Plan&& other ) noexcept;
    /** @brief Move-assign, destroying any plan this held. */
    Plan& operator=( Plan&& other ) noexcept;
    /** @brief Destroy the owned FFTW plan. */
    ~Plan();

    /** @brief Deleted copy constructor. */
    Plan( const Plan& )            = delete;
    /** @brief Deleted copy assignment. */
    Plan& operator=( const Plan& ) = delete;

    /** @brief Whether a plan is owned and executable. */
    explicit operator bool() const noexcept;

    /** @brief Run the plan on a fresh in/out pair (FFTW new-array execute). */
    template <typename T>
    void execute( std::complex<T>* in, std::complex<T>* out ) const {
        if ( plan_ && exec_ ) exec_( plan_, in, out );
    }

    /** @brief Create a 1D plan over @p n single-precision complex samples. */
    static Plan create_1d( int n, std::complex<float>* in, std::complex<float>* out, Direction dir );
    /** @brief Create a 1D plan over @p n double-precision complex samples. */
    static Plan create_1d( int n, std::complex<double>* in, std::complex<double>* out, Direction dir );
    /** @brief Create a 2D plan over an n0×n1 single-precision complex buffer. */
    static Plan create_2d( int n0, int n1, std::complex<float>* in, std::complex<float>* out, Direction dir );
    /** @brief Create a 2D plan over an n0×n1 double-precision complex buffer. */
    static Plan create_2d( int n0, int n1, std::complex<double>* in, std::complex<double>* out, Direction dir );

   private:
    /** @brief Adopt a raw FFTW plan plus its execute/destroy function pointers. */
    Plan( void* plan, void ( *exec )( void*, void*, void* ), void ( *destroy )( void* ) ) noexcept;

    void* plan_                          = nullptr; ///< the FFTW plan handle.
    void ( *exec_ )( void*, void*, void* ) = nullptr; ///< FFTW execute function.
    void ( *destroy_ )( void* )            = nullptr; ///< FFTW plan destructor.
};

// One-shot transforms with plan reuse: a plan is created on first use for a
// given shape/direction and cached for the process lifetime. Thread-safe.

/** @brief In-place 1D transform over n complex samples. */
void transform_1d( std::complex<float>* data, int n, Direction dir );
void transform_1d( std::complex<double>* data, int n, Direction dir );

/**
 * @brief 2D transform over an n0 x n1 complex buffer (row-major). in == out for an
 * in-place transform.
 */
void transform_2d( std::complex<float>* in, std::complex<float>* out, int n0, int n1, Direction dir );
void transform_2d( std::complex<double>* in, std::complex<double>* out, int n0, int n1, Direction dir );

} // namespace PHOENIX::Compute::Host::FFT
