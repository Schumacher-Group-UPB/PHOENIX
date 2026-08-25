// Backend-neutral Philox RNG (include/backend/rng_philox.hpp).
//
// Every kernel here is a DSL kernel launched through KernelRuntime, so this file
// contains no backend API calls at all. nvcc-compiled only because
// TaggedDeviceBuffer (its scratch) lives in a thrust-backed header.

#include "backend/rng_philox.hpp"

#include <algorithm>
#include <map>

#include "backend/dispatcher.hpp"
#include "backend/launch_types.hpp"
#include "kernel/philox.cuh"

namespace PHOENIX {

void RngPhilox::reseed( Type::uint32 seed ) {
    seed_ = seed;
    step_ = 0;
}

void RngPhilox::generateNoise( void* buffer, Type::uint32 count, DSL::VectorType elem, Type::real real_amp,
                               Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    generatePhilox( buffer, count, elem, real_amp, imag_amp, req );
}

void RngPhilox::launchPhiloxFill( void* buffer, Type::uint32 count, Type::real real_amp,
                                Type::real imag_amp, const std::string& prefix, bool gaussian ) {
    KernelRuntime::Key key;
    key.family = gaussian ? KernelRuntime::Family::RngGaussian : KernelRuntime::Family::RngUniform;
    key.n = int( count );

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    overrides["seed"] = { double( seed_ ), 0.0 };
    overrides["step"] = { double( step_ ), 0.0 };
    overrides["real_amp"] = { double( real_amp ), 0.0 };
    overrides["imag_amp"] = { double( imag_amp ), 0.0 };

    KernelRuntime::MatrixBindings m;
    m.emplace( "buffer", DSL::SlangBuffer{ buffer, count } );
    kernels_.launch( key, m, 0, defaultLaunchShape( block_size_, count ), prefix.c_str(), 0, 0, &overrides );
}

void RngPhilox::launchNoiseConvolve( void* in, void* out, const Compute::Device::NoiseRequest& req,
                                   Type::real sigma, int axis, const char* prefix ) {
    const Type::uint32 count = req.width * req.height;
    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::NoiseConvolve;
    key.axis = axis;
    key.n = int( count );

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    overrides["width"] = { double( req.width ), 0.0 };
    overrides["height"] = { double( req.height ), 0.0 };
    overrides["sigma"] = { double( sigma ), 0.0 };

    KernelRuntime::MatrixBindings m;
    m.emplace( "in", DSL::SlangBuffer{ in, count } );
    m.emplace( "out", DSL::SlangBuffer{ out, count } );
    kernels_.launch( key, m, 0, defaultLaunchShape( block_size_, count ), prefix, 0, 0, &overrides );
}

void RngPhilox::launchNoiseScale( void* buffer, Type::uint32 count, Type::real real_scale, Type::real imag_scale ) {
    KernelRuntime::Key key;
    key.family = KernelRuntime::Family::NoiseScale;
    key.n = int( count );

    std::map<std::string, KernelRuntime::ScalarValue> overrides;
    overrides["real_scale"] = { double( real_scale ), 0.0 };
    overrides["imag_scale"] = { double( imag_scale ), 0.0 };

    KernelRuntime::MatrixBindings m;
    m.emplace( "buffer", DSL::SlangBuffer{ buffer, count } );
    kernels_.launch( key, m, 0, defaultLaunchShape( block_size_, count ), "noise_scale", 0, 0, &overrides );
}

void RngPhilox::generatePhilox( void* buffer, Type::uint32 count, DSL::VectorType elem, Type::real real_amp, Type::real imag_amp, const Compute::Device::NoiseRequest& req ) {
    // The Philox DSL kernels resolve their buffer type at the run's precision
    // ceiling, which is exactly `elem` (the matrix's device complex type), so
    // the void* buffer is bound as-is.
    const auto whiteGaussian = [&]( void* dst, Type::real ra, Type::real ia ) {
        launchPhiloxFill( dst, count, ra, ia, "random_number_gen", true );
    };

    switch ( req.type ) {
        case Compute::Device::NoiseType::Random:
            launchPhiloxFill( buffer, count, real_amp, imag_amp, "random_number_gen", false );
            break;
        case Compute::Device::NoiseType::Correlated:
            generateCorrelated( buffer, count, elem, real_amp, imag_amp, req, whiteGaussian );
            break;
        default:
            whiteGaussian( buffer, real_amp, imag_amp );
            break;
    }
    step_++;
}


} // namespace PHOENIX
