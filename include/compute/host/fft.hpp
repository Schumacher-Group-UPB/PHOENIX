#pragma once

// Host-side FFT primitives (PHOENIX::Compute::Host::FFT).
//
// Backed by FFTW today (see cmake/fftw.cmake) and usable from every PHOENIX
// build — the solver's CPU SSFM path and the GUI's spectral analysis both go
// through this interface. The surface below is deliberately small and
// backend-agnostic so a future host implementation can replace FFTW behind
// the same names.
//
// The two precision overloads map to the fftw_* (double) and fftwf_* (single)
// symbol sets; std::complex<T> buffers are bit-compatible with the FFTW
// complex types and are passed by reinterpret-cast.

#include <complex>

namespace PHOENIX::Compute::Host::FFT {

enum class Direction { forward, inverse };

// RAII wrapper owning an FFTW plan. Move-only; the plan is destroyed on
// destruction. Execution uses FFTW's new-array execute so a cached plan can
// run on freshly allocated buffers.
class Plan {
   public:
    Plan() = default;
    Plan( Plan&& other ) noexcept;
    Plan& operator=( Plan&& other ) noexcept;
    ~Plan();

    Plan( const Plan& )            = delete;
    Plan& operator=( const Plan& ) = delete;

    explicit operator bool() const noexcept;

    template <typename T>
    void execute( std::complex<T>* in, std::complex<T>* out ) const {
        if ( plan_ && exec_ ) exec_( plan_, in, out );
    }

    static Plan create_1d( int n, std::complex<float>* in, std::complex<float>* out, Direction dir );
    static Plan create_1d( int n, std::complex<double>* in, std::complex<double>* out, Direction dir );
    static Plan create_2d( int n0, int n1, std::complex<float>* in, std::complex<float>* out, Direction dir );
    static Plan create_2d( int n0, int n1, std::complex<double>* in, std::complex<double>* out, Direction dir );

   private:
    Plan( void* plan, void ( *exec )( void*, void*, void* ), void ( *destroy )( void* ) ) noexcept;

    void* plan_                          = nullptr;
    void ( *exec_ )( void*, void*, void* ) = nullptr;
    void ( *destroy_ )( void* )            = nullptr;
};

// One-shot transforms with plan reuse: a plan is created on first use for a
// given shape/direction and cached for the process lifetime. Thread-safe.

// In-place 1D transform over n complex samples.
void transform_1d( std::complex<float>* data, int n, Direction dir );
void transform_1d( std::complex<double>* data, int n, Direction dir );

// 2D transform over an n0 x n1 complex buffer (row-major). in == out for an
// in-place transform.
void transform_2d( std::complex<float>* in, std::complex<float>* out, int n0, int n1, Direction dir );
void transform_2d( std::complex<double>* in, std::complex<double>* out, int n0, int n1, Direction dir );

} // namespace PHOENIX::Compute::Host::FFT
