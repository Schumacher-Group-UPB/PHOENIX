/**
 * @file fft.cpp
 * @brief Host FFTW plans and the process-lifetime plan cache.
 */

#include "compute/host/fft.hpp"

#include <fftw3.h>

#include <mutex>
#include <utility>
#include <vector>

namespace PHOENIX::Compute::Host::FFT {

namespace {

/**
 * @brief Binds one precision to the matching FFTW symbol set.
 * Plans are built with FFTW_ESTIMATE because they are always executed with
 * new-array execute on freshly allocated buffers; measuring plans against these
 * placeholder arrays would buy nothing.
 * @tparam T Real scalar type (`float` or `double`).
 */
template <typename T>
struct FftwApi;

/**
 * @brief Single-precision FFTW bindings.
 */
template <>
struct FftwApi<float> {
    /**
     * @brief FFTW plan handle type of this precision.
     */
    using PlanT = fftwf_plan;
    /**
     * @brief Creates a 1D complex plan with `FFTW_ESTIMATE`.
     * @param[in] n [int] Number of complex samples.
     * @param[in,out] in [void*] Input array.
     * @param[in,out] out [void*] Output array.
     * @param[in] sign [int] FFTW sign constant (`FFTW_FORWARD` or `FFTW_BACKWARD`).
     * @return [PlanT] Created plan, or null when FFTW cannot plan.
     */
    static PlanT plan_1d( int n, void* in, void* out, int sign ) {
        return fftwf_plan_dft_1d( n, static_cast<fftwf_complex*>( in ), static_cast<fftwf_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    /**
     * @brief Creates a 2D complex plan with `FFTW_ESTIMATE`.
     * @param[in] n0 [int] Extent of the slow (row) dimension.
     * @param[in] n1 [int] Extent of the fast (column) dimension.
     * @param[in,out] in [void*] Input array.
     * @param[in,out] out [void*] Output array.
     * @param[in] sign [int] FFTW sign constant (`FFTW_FORWARD` or `FFTW_BACKWARD`).
     * @return [PlanT] Created plan, or null when FFTW cannot plan.
     */
    static PlanT plan_2d( int n0, int n1, void* in, void* out, int sign ) {
        return fftwf_plan_dft_2d( n0, n1, static_cast<fftwf_complex*>( in ), static_cast<fftwf_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    /**
     * @brief Runs `p` on new input and output arrays.
     * @param[in] p [PlanT] Plan handle.
     * @param[in,out] in [void*] Input array.
     * @param[in,out] out [void*] Output array.
     */
    static void execute( PlanT p, void* in, void* out ) {
        fftwf_execute_dft( p, static_cast<fftwf_complex*>( in ), static_cast<fftwf_complex*>( out ) );
    }
    /**
     * @brief Destroys `p`.
     * @param[in] p [PlanT] Plan handle.
     */
    static void destroy( PlanT p ) { fftwf_destroy_plan( p ); }
};

/**
 * @brief Double-precision FFTW bindings.
 */
template <>
struct FftwApi<double> {
    /**
     * @brief FFTW plan handle type of this precision.
     */
    using PlanT = fftw_plan;
    /**
     * @brief Creates a 1D complex plan with `FFTW_ESTIMATE`.
     * @param[in] n [int] Number of complex samples.
     * @param[in,out] in [void*] Input array.
     * @param[in,out] out [void*] Output array.
     * @param[in] sign [int] FFTW sign constant (`FFTW_FORWARD` or `FFTW_BACKWARD`).
     * @return [PlanT] Created plan, or null when FFTW cannot plan.
     */
    static PlanT plan_1d( int n, void* in, void* out, int sign ) {
        return fftw_plan_dft_1d( n, static_cast<fftw_complex*>( in ), static_cast<fftw_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    /**
     * @brief Creates a 2D complex plan with `FFTW_ESTIMATE`.
     * @param[in] n0 [int] Extent of the slow (row) dimension.
     * @param[in] n1 [int] Extent of the fast (column) dimension.
     * @param[in,out] in [void*] Input array.
     * @param[in,out] out [void*] Output array.
     * @param[in] sign [int] FFTW sign constant (`FFTW_FORWARD` or `FFTW_BACKWARD`).
     * @return [PlanT] Created plan, or null when FFTW cannot plan.
     */
    static PlanT plan_2d( int n0, int n1, void* in, void* out, int sign ) {
        return fftw_plan_dft_2d( n0, n1, static_cast<fftw_complex*>( in ), static_cast<fftw_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    /**
     * @brief Runs `p` on new input and output arrays.
     * @param[in] p [PlanT] Plan handle.
     * @param[in,out] in [void*] Input array.
     * @param[in,out] out [void*] Output array.
     */
    static void execute( PlanT p, void* in, void* out ) {
        fftw_execute_dft( p, static_cast<fftw_complex*>( in ), static_cast<fftw_complex*>( out ) );
    }
    /**
     * @brief Destroys `p`.
     * @param[in] p [PlanT] Plan handle.
     */
    static void destroy( PlanT p ) { fftw_destroy_plan( p ); }
};

/**
 * @brief Maps a transform direction onto FFTW's sign convention.
 * @param[in] dir [Direction] Transform direction.
 * @return [int] `FFTW_BACKWARD` for inverse, `FFTW_FORWARD` otherwise.
 */
int toSign( Direction dir ) {
    return dir == Direction::inverse ? FFTW_BACKWARD : FFTW_FORWARD;
}

/**
 * @brief Cache key of a 1-D plan: length and direction.
 */
struct Key1d {
    int       n; ///< Transform length in samples.
    Direction dir; ///< Transform direction.
    /**
     * @brief Member-wise equality.
     * @return [bool] `true` when all members compare equal.
     */
    bool operator==( const Key1d& ) const = default;
};

/**
 * @brief Cache key of a 2-D plan: both extents and direction.
 */
struct Key2d {
    int       n0, n1; ///< Extents of the slow and fast dimensions.
    Direction dir; ///< Transform direction.
    /**
     * @brief Member-wise equality.
     * @return [bool] `true` when all members compare equal.
     */
    bool operator==( const Key2d& ) const = default;
};

}

Plan::Plan( Plan&& other ) noexcept
    : plan_( other.plan_ ), exec_( other.exec_ ), destroy_( other.destroy_ ) {
    other.plan_    = nullptr;
    other.exec_    = nullptr;
    other.destroy_ = nullptr;
}

/**
 * @brief Destroys any held plan, then takes over `other`'s.
 * @param[in] other [Plan&&] Plan whose FFTW plan and function pointers are taken.
 * @return [Plan& Plan::] `*this`.
 */
Plan& Plan::operator=( Plan&& other ) noexcept {
    if ( this != &other ) {
        if ( plan_ && destroy_ ) destroy_( plan_ );
        plan_    = other.plan_;
        exec_    = other.exec_;
        destroy_ = other.destroy_;
        other.plan_    = nullptr;
        other.exec_    = nullptr;
        other.destroy_ = nullptr;
    }
    return *this;
}

Plan::~Plan() {
    if ( plan_ && destroy_ ) destroy_( plan_ );
}

Plan::Plan( void* plan, void ( *exec )( void*, void*, void* ), void ( *destroy )( void* ) ) noexcept
    : plan_( plan ), exec_( exec ), destroy_( destroy ) {}

/// @brief True when a plan handle is held.
Plan::operator bool() const noexcept {
    return plan_ != nullptr;
}

Plan Plan::create_1d( int n, std::complex<float>* in, std::complex<float>* out, Direction dir ) {
    using Api     = FftwApi<float>;
    const auto p  = Api::plan_1d( n, in, out, toSign( dir ) );
    return Plan( p, +[]( void* plan, void* a, void* b ) { Api::execute( static_cast<Api::PlanT>( plan ), a, b ); },
                 +[]( void* plan ) { Api::destroy( static_cast<Api::PlanT>( plan ) ); } );
}

Plan Plan::create_1d( int n, std::complex<double>* in, std::complex<double>* out, Direction dir ) {
    using Api     = FftwApi<double>;
    const auto p  = Api::plan_1d( n, in, out, toSign( dir ) );
    return Plan( p, +[]( void* plan, void* a, void* b ) { Api::execute( static_cast<Api::PlanT>( plan ), a, b ); },
                 +[]( void* plan ) { Api::destroy( static_cast<Api::PlanT>( plan ) ); } );
}

Plan Plan::create_2d( int n0, int n1, std::complex<float>* in, std::complex<float>* out, Direction dir ) {
    using Api     = FftwApi<float>;
    const auto p  = Api::plan_2d( n0, n1, in, out, toSign( dir ) );
    return Plan( p, +[]( void* plan, void* a, void* b ) { Api::execute( static_cast<Api::PlanT>( plan ), a, b ); },
                 +[]( void* plan ) { Api::destroy( static_cast<Api::PlanT>( plan ) ); } );
}

Plan Plan::create_2d( int n0, int n1, std::complex<double>* in, std::complex<double>* out, Direction dir ) {
    using Api     = FftwApi<double>;
    const auto p  = Api::plan_2d( n0, n1, in, out, toSign( dir ) );
    return Plan( p, +[]( void* plan, void* a, void* b ) { Api::execute( static_cast<Api::PlanT>( plan ), a, b ); },
                 +[]( void* plan ) { Api::destroy( static_cast<Api::PlanT>( plan ) ); } );
}

template <typename T>
/**
 * @brief In-place 1-D transform using a cached plan for (n, dir).
 * One function-local cache per precision, guarded by its own mutex. The plan is
 * planned against `data` but re-executed through new-array execute, so later
 * calls may pass any buffer of the same length.
 * @tparam T Real scalar type (`float` or `double`).
 * @param[in,out] data [std::complex<T>*] Buffer transformed in place.
 * @param[in] n [int] Number of complex samples.
 * @param[in] dir [Direction] Transform direction.
 */
void transform_1d_impl( std::complex<T>* data, int n, Direction dir ) {
    static std::mutex                                      mtx;
    static std::vector<std::pair<Key1d, Plan>>             cache;
    const Key1d                                            key{ n, dir };
    std::lock_guard<std::mutex>                            lock( mtx );
    Plan*                                                  plan = nullptr;
    for ( auto& e : cache ) {
        if ( e.first == key ) {
            plan = &e.second;
            break;
        }
    }
    if ( !plan ) {
        cache.emplace_back( key, Plan::create_1d( n, data, data, dir ) );
        plan = &cache.back().second;
    }
    plan->execute( data, data );
}

void transform_1d( std::complex<float>* data, int n, Direction dir ) {
    transform_1d_impl( data, n, dir );
}

void transform_1d( std::complex<double>* data, int n, Direction dir ) {
    transform_1d_impl( data, n, dir );
}

template <typename T>
/**
 * @brief 2-D transform through a cached plan for (n0, n1, dir).
 * Same cache shape as the 1-D path, one per precision. `in == out` is legal
 * because FFTW's new-array execute supports in-place application.
 * @tparam T Real scalar type (`float` or `double`).
 * @param[in,out] in [std::complex<T>*] Input buffer; used for planning and execution.
 * @param[in,out] out [std::complex<T>*] Output buffer; may equal `in`.
 * @param[in] n0 [int] Extent of the slow (row) dimension.
 * @param[in] n1 [int] Extent of the fast (column) dimension.
 * @param[in] dir [Direction] Transform direction.
 */
void transform_2d_impl( std::complex<T>* in, std::complex<T>* out, int n0, int n1, Direction dir ) {
    static std::mutex                                      mtx;
    static std::vector<std::pair<Key2d, Plan>>             cache;
    const Key2d                                            key{ n0, n1, dir };
    std::lock_guard<std::mutex>                            lock( mtx );
    Plan*                                                  plan = nullptr;
    for ( auto& e : cache ) {
        if ( e.first == key ) {
            plan = &e.second;
            break;
        }
    }
    if ( !plan ) {
        cache.emplace_back( key, Plan::create_2d( n0, n1, in, out, dir ) );
        plan = &cache.back().second;
    }
    plan->execute( in, out );
}

void transform_2d( std::complex<float>* in, std::complex<float>* out, int n0, int n1, Direction dir ) {
    transform_2d_impl( in, out, n0, n1, dir );
}

void transform_2d( std::complex<double>* in, std::complex<double>* out, int n0, int n1, Direction dir ) {
    transform_2d_impl( in, out, n0, n1, dir );
}

}
