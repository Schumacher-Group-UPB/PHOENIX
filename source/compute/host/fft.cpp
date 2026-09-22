#include "compute/host/fft.hpp"

#include <fftw3.h>

#include <mutex>
#include <utility>
#include <vector>

namespace PHOENIX::Compute::Host::FFT {

namespace {

// Per-precision FFTW API dispatch. FFTW_ESTIMATE is safe because the plan is
// always executed with new-array execute on freshly allocated buffers.
template <typename T>
struct FftwApi;

template <>
struct FftwApi<float> {
    using PlanT = fftwf_plan;
    static PlanT plan_1d( int n, void* in, void* out, int sign ) {
        return fftwf_plan_dft_1d( n, static_cast<fftwf_complex*>( in ), static_cast<fftwf_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    static PlanT plan_2d( int n0, int n1, void* in, void* out, int sign ) {
        return fftwf_plan_dft_2d( n0, n1, static_cast<fftwf_complex*>( in ), static_cast<fftwf_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    static void execute( PlanT p, void* in, void* out ) {
        fftwf_execute_dft( p, static_cast<fftwf_complex*>( in ), static_cast<fftwf_complex*>( out ) );
    }
    static void destroy( PlanT p ) { fftwf_destroy_plan( p ); }
};

template <>
struct FftwApi<double> {
    using PlanT = fftw_plan;
    static PlanT plan_1d( int n, void* in, void* out, int sign ) {
        return fftw_plan_dft_1d( n, static_cast<fftw_complex*>( in ), static_cast<fftw_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    static PlanT plan_2d( int n0, int n1, void* in, void* out, int sign ) {
        return fftw_plan_dft_2d( n0, n1, static_cast<fftw_complex*>( in ), static_cast<fftw_complex*>( out ), sign, FFTW_ESTIMATE );
    }
    static void execute( PlanT p, void* in, void* out ) {
        fftw_execute_dft( p, static_cast<fftw_complex*>( in ), static_cast<fftw_complex*>( out ) );
    }
    static void destroy( PlanT p ) { fftw_destroy_plan( p ); }
};

int toSign( Direction dir ) {
    return dir == Direction::inverse ? FFTW_BACKWARD : FFTW_FORWARD;
}

struct Key1d {
    int       n;
    Direction dir;
    bool operator==( const Key1d& ) const = default;
};

struct Key2d {
    int       n0, n1;
    Direction dir;
    bool operator==( const Key2d& ) const = default;
};

} // namespace

Plan::Plan( Plan&& other ) noexcept
    : plan_( other.plan_ ), exec_( other.exec_ ), destroy_( other.destroy_ ) {
    other.plan_    = nullptr;
    other.exec_    = nullptr;
    other.destroy_ = nullptr;
}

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

} // namespace PHOENIX::Compute::Host::FFT
