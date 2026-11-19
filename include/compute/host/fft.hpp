#pragma once

/**
 * @file fft.hpp
 * @brief Host-side FFT primitives backed by FFTW.
 *
 * The precision overloads map to the fftw_ (double) and fftwf_ (single) symbol sets; std::complex
 * buffers are bit-compatible with FFTW's complex types.
 */

#include <complex>

namespace PHOENIX::Compute::Host::FFT {

/**
 * @brief Transform direction.
 */
enum class Direction {
    forward, ///< forward transform.
    inverse, ///< inverse transform.
};

/**
 * @brief RAII wrapper owning an FFTW plan. Move-only.
 * @note Execution uses FFTW's new-array execute, so a cached plan can run on freshly allocated
 * buffers.
 */
class Plan {
   public:
    /**
     * @brief Construct an empty (unplanned) handle.
     */
    Plan() = default;
    /**
     * @brief Takes over `other`'s plan and leaves it empty.
     * @param[in] other [Plan&&] Plan whose FFTW plan and function pointers are taken; left empty afterwards.
     */
    Plan( Plan&& other ) noexcept;
    /**
     * @brief Move-assign, destroying any plan this held.
     * @param[in] other [Plan&&] Plan whose FFTW plan and function pointers are taken; left empty afterwards.
     * @return [Plan&] `*this`.
     */
    Plan& operator=( Plan&& other ) noexcept;
    /**
     * @brief Destroy the owned FFTW plan.
     */
    ~Plan();

    /**
     * @brief Deleted copy constructor.
     */
    Plan( const Plan& )            = delete;
    /**
     * @brief Deleted copy assignment.
     * @return [Plan&] `*this`.
     */
    Plan& operator=( const Plan& ) = delete;

    explicit operator bool() const noexcept; ///< Whether a plan is owned and executable.

    /**
     * @brief Run the plan on a fresh in/out pair (FFTW new-array execute).
     * @tparam T Real scalar type of the complex samples (`float` or `double`).
     * @param[in,out] in [std::complex<T>*] Complex buffer passed to the plan's new-array execute; must match the planned shape and alignment.
     * @param[in,out] out [std::complex<T>*] Complex buffer passed to the plan's new-array execute; must match the planned shape and alignment.
     */
    template <typename T>
    void execute( std::complex<T>* in, std::complex<T>* out ) const {
        if ( plan_ && exec_ ) exec_( plan_, in, out );
    }

    /**
     * @brief Create a 1D plan over @p n single-precision complex samples.
     * @param[in] n [int] Number of complex samples.
     * @param[in,out] in [std::complex<float>*] Input buffer of `n` (or `n0*n1`) complex samples used to plan; overwritten when planned in-place.
     * @param[in,out] out [std::complex<float>*] Output buffer of the same length; may equal `in` for an in-place transform.
     * @param[in] dir [Direction] Transform direction.
     * @return [Plan] Plan owning the FFTW handle.
     */
    static Plan create_1d( int n, std::complex<float>* in, std::complex<float>* out, Direction dir );
    /**
     * @brief Create a 1D plan over @p n double-precision complex samples.
     * @param[in] n [int] Number of complex samples.
     * @param[in,out] in [std::complex<double>*] Input buffer of `n` (or `n0*n1`) complex samples used to plan; overwritten when planned in-place.
     * @param[in,out] out [std::complex<double>*] Output buffer of the same length; may equal `in` for an in-place transform.
     * @param[in] dir [Direction] Transform direction.
     * @return [Plan] Plan owning the FFTW handle.
     */
    static Plan create_1d( int n, std::complex<double>* in, std::complex<double>* out, Direction dir );
    /**
     * @brief Create a 2D plan over an n0×n1 single-precision complex buffer.
     * @param[in] n0 [int] Extent of the slow (row) dimension.
     * @param[in] n1 [int] Extent of the fast (column) dimension.
     * @param[in,out] in [std::complex<float>*] Input buffer of `n` (or `n0*n1`) complex samples used to plan; overwritten when planned in-place.
     * @param[in,out] out [std::complex<float>*] Output buffer of the same length; may equal `in` for an in-place transform.
     * @param[in] dir [Direction] Transform direction.
     * @return [Plan] Plan owning the FFTW handle.
     */
    static Plan create_2d( int n0, int n1, std::complex<float>* in, std::complex<float>* out, Direction dir );
    /**
     * @brief Create a 2D plan over an n0×n1 double-precision complex buffer.
     * @param[in] n0 [int] Extent of the slow (row) dimension.
     * @param[in] n1 [int] Extent of the fast (column) dimension.
     * @param[in,out] in [std::complex<double>*] Input buffer of `n` (or `n0*n1`) complex samples used to plan; overwritten when planned in-place.
     * @param[in,out] out [std::complex<double>*] Output buffer of the same length; may equal `in` for an in-place transform.
     * @param[in] dir [Direction] Transform direction.
     * @return [Plan] Plan owning the FFTW handle.
     */
    static Plan create_2d( int n0, int n1, std::complex<double>* in, std::complex<double>* out, Direction dir );

   private:
    /**
     * @brief Adopt a raw FFTW plan plus its execute/destroy function pointers.
     * @param[in,out] plan [void*] Raw FFTW plan handle, ownership transferred.
     * @param[in,out] exec [void ( * )( void*, void*, void* )] Function that runs the plan with new input and output arrays.
     * @param[in,out] destroy [void ( * )( void* )] Function that destroys the plan.
     */
    Plan( void* plan, void ( *exec )( void*, void*, void* ), void ( *destroy )( void* ) ) noexcept;

    void* plan_                          = nullptr; ///< the FFTW plan handle.
    void ( *exec_ )( void*, void*, void* ) = nullptr; ///< FFTW execute function.
    void ( *destroy_ )( void* )            = nullptr; ///< FFTW plan destructor.
};

/**
 * @brief In-place 1D transform over @p n complex samples.
 * @param[in,out] data [std::complex<float>*] Buffer transformed in place.
 * @param[in] n [int] Number of complex samples.
 * @param[in] dir [Direction] Transform direction.
 * @note The plan is created on first use for a shape and direction and cached for the process
 * lifetime; the cache is thread-safe.
 */
void transform_1d( std::complex<float>* data, int n, Direction dir );
/**
 * @brief In-place 1D transform over @p n complex samples.
 * @param[in,out] data [std::complex<double>*] Buffer transformed in place.
 * @param[in] n [int] Number of complex samples.
 * @param[in] dir [Direction] Transform direction.
 * @note The plan is created on first use for a shape and direction and cached for the process
 * lifetime; the cache is thread-safe.
 */
void transform_1d( std::complex<double>* data, int n, Direction dir );

/**
 * @brief 2D transform over an n0 x n1 row-major buffer; in == out is in-place.
 * @param[in,out] in [std::complex<float>*] Input buffer of `n` (or `n0*n1`) complex samples used to plan; overwritten when planned in-place.
 * @param[in,out] out [std::complex<float>*] Output buffer of the same length; may equal `in` for an in-place transform.
 * @param[in] n0 [int] Extent of the slow (row) dimension.
 * @param[in] n1 [int] Extent of the fast (column) dimension.
 * @param[in] dir [Direction] Transform direction.
 */
void transform_2d( std::complex<float>* in, std::complex<float>* out, int n0, int n1, Direction dir );
/**
 * @brief 2D transform over an n0 x n1 row-major buffer; in == out is in-place.
 * @param[in,out] in [std::complex<double>*] Input buffer of `n` (or `n0*n1`) complex samples used to plan; overwritten when planned in-place.
 * @param[in,out] out [std::complex<double>*] Output buffer of the same length; may equal `in` for an in-place transform.
 * @param[in] n0 [int] Extent of the slow (row) dimension.
 * @param[in] n1 [int] Extent of the fast (column) dimension.
 * @param[in] dir [Direction] Transform direction.
 */
void transform_2d( std::complex<double>* in, std::complex<double>* out, int n0, int n1, Direction dir );

}
