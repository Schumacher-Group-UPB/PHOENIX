// PHOENIX_vulkan_fft_test — standalone verification of FFTVulkan (VkFFT).
//
// A round trip alone would prove nothing about the CONVENTION: forward and
// inverse cancel each other even if both use the wrong sign or the wrong
// normalization, and the SSFM would then be quietly wrong. So the real check
// here is element-wise against PHOENIX::Compute::Host::FFT (FFTW), which is the
// same convention cuFFT uses — unnormalized in both directions, forward =
// exp(-i...). The round trip is kept as a second, cheaper signal.
//
// Covered: 1-D and a NON-SQUARE 2-D shape (a square one cannot catch a swapped
// axis order), fp32 and — where the device supports it — fp64, in-place and
// out-of-place, and the plan cache (a repeated shape must not build a plan).
//
// Exit code 0 on success, 1 on any mismatch, 2 when the machine has no Vulkan
// device at all (nothing to test, not a failure of this code).

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#include "backend/vulkan/buffer_vulkan.hpp"
#include "backend/vulkan/fft_vulkan.hpp"
#include "backend/vulkan/vk_allocation_registry.hpp"
#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "compute/host/fft.hpp"

namespace {

int failures = 0;

void check( bool condition, const std::string& what ) {
    std::cout << ( condition ? "  PASS  " : "  FAIL  " ) << what << std::endl;
    if ( !condition ) failures++;
}

// Reference input: a Gaussian plus two pure tones. The Gaussian gives a smooth,
// broadband spectrum; the tones put energy in exactly two bins, so a swapped
// axis order or a flipped sign moves them somewhere obvious.
std::vector<std::complex<double>> makeInput( int n0, int n1 ) {
    std::vector<std::complex<double>> data( (size_t)n0 * n1 );
    const double c0 = 0.5 * ( n0 - 1 );
    const double c1 = 0.5 * ( n1 - 1 );
    const double w0 = 0.18 * n0;
    const double w1 = 0.13 * n1;
    for ( int r = 0; r < n0; r++ ) {
        for ( int c = 0; c < n1; c++ ) {
            const double gauss = std::exp( -( ( r - c0 ) * ( r - c0 ) / ( 2 * w0 * w0 ) + ( c - c1 ) * ( c - c1 ) / ( 2 * w1 * w1 ) ) );
            const double phase_a = 2.0 * std::numbers::pi * ( 3.0 * r / n0 + 5.0 * c / n1 );
            const double phase_b = 2.0 * std::numbers::pi * ( -7.0 * r / n0 + 2.0 * c / n1 );
            data[(size_t)r * n1 + c] = std::complex<double>( gauss, 0.0 ) + 0.5 * std::polar( 1.0, phase_a ) + 0.25 * std::polar( 1.0, phase_b );
        }
    }
    return data;
}

// Max |a-b| relative to the largest reference magnitude. Per-element relative
// error is meaningless for an FFT: most bins are near zero, so a normal
// rounding error there would blow up the ratio. Scaling by the spectrum's peak
// is the standard measure and is what a wrong convention would fail.
double maxRelativeError( const std::vector<std::complex<double>>& got, const std::vector<std::complex<double>>& expect ) {
    double peak = 0.0;
    for ( const auto& v : expect ) peak = std::max( peak, std::abs( v ) );
    if ( peak == 0.0 ) peak = 1.0;
    double worst = 0.0;
    for ( size_t i = 0; i < got.size(); i++ ) worst = std::max( worst, std::abs( got[i] - expect[i] ) / peak );
    return worst;
}

// Device-precision staging: the device buffers hold complex<float> or
// complex<double> depending on the ceiling, while the test's reference data is
// always fp64.
template <typename T>
void writeBuffer( PHOENIX::BufferVulkan& buffer, const std::vector<std::complex<double>>& src ) {
    std::vector<std::complex<T>> staged( src.size() );
    for ( size_t i = 0; i < src.size(); i++ ) staged[i] = std::complex<T>( (T)src[i].real(), (T)src[i].imag() );
    buffer.copyIn( 0, staged.size() * sizeof( std::complex<T> ), staged.data() );
}

template <typename T>
std::vector<std::complex<double>> readBuffer( PHOENIX::BufferVulkan& buffer, size_t count ) {
    std::vector<std::complex<T>> staged( count );
    buffer.copyOut( 0, count * sizeof( std::complex<T> ), staged.data() );
    std::vector<std::complex<double>> out( count );
    for ( size_t i = 0; i < count; i++ ) out[i] = std::complex<double>( (double)staged[i].real(), (double)staged[i].imag() );
    return out;
}

// FFTW reference, always computed in fp64 regardless of the device precision:
// the point is to measure the device's error, not to reproduce it.
std::vector<std::complex<double>> hostForward( const std::vector<std::complex<double>>& input, int n0, int n1 ) {
    std::vector<std::complex<double>> out = input;
    if ( n0 == 1 )
        PHOENIX::Compute::Host::FFT::transform_1d( out.data(), n1, PHOENIX::Compute::Host::FFT::Direction::forward );
    else
        PHOENIX::Compute::Host::FFT::transform_2d( out.data(), out.data(), n0, n1, PHOENIX::Compute::Host::FFT::Direction::forward );
    return out;
}

struct CaseResult {
    double forward_error = 0.0;
    double roundtrip_error = 0.0;
};

// One shape at one precision. `n0 == 1` means a 1-D transform of length n1.
template <typename T>
CaseResult runCase( PHOENIX::VK::Context& context, PHOENIX::FFTVulkan& fft, int n0, int n1 ) {
    using Direction = PHOENIX::Compute::Device::FFT::Direction;

    const size_t count = (size_t)n0 * n1;
    const size_t bytes = count * sizeof( std::complex<T> );
    const auto input = makeInput( n0, n1 );

    PHOENIX::BufferVulkan source( context, bytes, PHOENIX::BufferPersistence::PersistentDevice, "fft_test_src" );
    PHOENIX::BufferVulkan target( context, bytes, PHOENIX::BufferPersistence::PersistentDevice, "fft_test_dst" );
    writeBuffer<T>( source, input );
    // Read back at DEVICE precision, so the "input untouched" check below can
    // demand bit equality instead of a tolerance.
    const auto source_before = readBuffer<T>( source, count );

    // The neutral interface takes a void*; on Vulkan that void* carries the
    // buffer device address, which FFTVulkan resolves through the registry.
    auto* src_ptr = reinterpret_cast<void*>( (std::uintptr_t)source.deviceAddress() );
    auto* dst_ptr = reinterpret_cast<void*>( (std::uintptr_t)target.deviceAddress() );

    if ( n0 == 1 ) {
        // 1-D is in-place by contract, so transform a copy of the input.
        writeBuffer<T>( target, input );
        fft.transform_1d( dst_ptr, (PHOENIX::Type::uint32)n1, Direction::forward );
    } else {
        fft.transform_2d( src_ptr, dst_ptr, (PHOENIX::Type::uint32)n0, (PHOENIX::Type::uint32)n1, Direction::forward );
    }

    const auto device_forward = readBuffer<T>( target, count );
    const auto host_forward = hostForward( input, n0, n1 );

    CaseResult result;
    result.forward_error = maxRelativeError( device_forward, host_forward );

    // Inverse, in place on the forward result. Unnormalized in both directions
    // (cuFFT/FFTW convention), so the round trip comes back scaled by N.
    if ( n0 == 1 )
        fft.transform_1d( dst_ptr, (PHOENIX::Type::uint32)n1, Direction::inverse );
    else
        fft.transform_2d( dst_ptr, dst_ptr, (PHOENIX::Type::uint32)n0, (PHOENIX::Type::uint32)n1, Direction::inverse );

    auto device_roundtrip = readBuffer<T>( target, count );
    for ( auto& v : device_roundtrip ) v /= (double)count;
    result.roundtrip_error = maxRelativeError( device_roundtrip, input );

    // Out-of-place must leave the source untouched — the SSFM relies on it.
    if ( n0 != 1 ) {
        const auto source_after = readBuffer<T>( source, count );
        check( source_after == source_before, "out-of-place 2D forward leaves the input buffer bit-identical" );
    }
    return result;
}

// A tolerance loose enough for the accumulated rounding of an N-point FFT at
// this precision, tight enough that any convention error (wrong sign -> O(1),
// normalization -> O(1), swapped axes -> O(1)) fails it by orders of magnitude.
template <typename T>
double tolerance( size_t count ) {
    const double eps = (double)std::numeric_limits<T>::epsilon();
    return 64.0 * eps * std::log2( (double)count + 2.0 );
}

template <typename T>
void runPrecision( PHOENIX::VK::Context& context, const std::string& label, PHOENIX::DSL::PrecisionCeiling ceiling ) {
    std::cout << "--- FFTVulkan, " << label << " ---" << std::endl;
    PHOENIX::FFTVulkan fft( context, ceiling );

    constexpr int k1dN = 512;
    // NON-SQUARE on purpose: a square grid cannot distinguish size[0]/size[1].
    constexpr int k2dRows = 64;
    constexpr int k2dCols = 128;

    const auto r1 = runCase<T>( context, fft, 1, k1dN );
    std::cout << "  1D  n=" << k1dN << "   forward vs FFTW: " << std::scientific << std::setprecision( 3 ) << r1.forward_error
              << "   round trip: " << r1.roundtrip_error << std::endl;
    check( r1.forward_error < tolerance<T>( k1dN ), label + " 1D forward matches FFTW element-wise" );
    check( r1.roundtrip_error < tolerance<T>( k1dN ), label + " 1D forward+inverse round-trips to the input" );
    check( fft.planCount() == 1, label + " 1D built exactly one plan (forward and inverse share it)" );

    // Same shape again: must reuse, not rebuild.
    const auto r1_again = runCase<T>( context, fft, 1, k1dN );
    check( fft.planCount() == 1, label + " repeating the 1D shape reuses the cached plan" );
    check( r1_again.forward_error < tolerance<T>( k1dN ), label + " the reused 1D plan still produces the FFTW result" );

    const auto r2 = runCase<T>( context, fft, k2dRows, k2dCols );
    const size_t count2d = (size_t)k2dRows * k2dCols;
    std::cout << "  2D  " << k2dRows << "x" << k2dCols << "  forward vs FFTW: " << r2.forward_error << "   round trip: " << r2.roundtrip_error << std::endl;
    check( r2.forward_error < tolerance<T>( count2d ), label + " 2D forward matches FFTW element-wise (row-major, n1 contiguous)" );
    check( r2.roundtrip_error < tolerance<T>( count2d ), label + " 2D forward+inverse round-trips to the input" );
    check( fft.planCount() == 2, label + " the 2D shape added exactly one more plan" );

    const auto r2_again = runCase<T>( context, fft, k2dRows, k2dCols );
    check( fft.planCount() == 2, label + " repeating the 2D shape reuses the cached plan" );
    check( r2_again.forward_error < tolerance<T>( count2d ), label + " the reused 2D plan still produces the FFTW result" );
}

} // namespace

int main( int argc, char** argv ) {
    const std::string hint = ( argc > 1 ) ? argv[1] : std::string{};

    const auto& devices = PHOENIX::VK::enumerateDevices();
    if ( devices.empty() ) {
        std::cout << "No Vulkan device found on this machine; nothing to test." << std::endl;
        return 2;
    }

    PHOENIX::VK::Context context( PHOENIX::VK::ContextCreateInfo{ .device_hint = hint } );
    const auto& caps = context.capabilities();
    std::cout << "device: " << caps.name << " (" << caps.type << "), fp64 " << ( caps.shader_float64 ? "supported" : "NOT supported" ) << std::endl;

    try {
        // The registry is the piece the FFT depends on; prove the resolution
        // itself before trusting a transform that silently relies on it.
        std::cout << "--- allocation registry ---" << std::endl;
        {
            PHOENIX::BufferVulkan probe( context, 4096, PHOENIX::BufferPersistence::PersistentDevice, "registry_probe" );
            const auto base = (vk::DeviceAddress)probe.deviceAddress();
            PHOENIX::VK::BufferSlice slice{};
            check( PHOENIX::VK::AllocationRegistry::instance().tryResolve( base, slice ) && slice.buffer == probe.handle() && slice.offset == 0,
                   "the allocation's base address resolves to its VkBuffer at offset 0" );
            check( PHOENIX::VK::AllocationRegistry::instance().tryResolve( base + 1024, slice ) && slice.buffer == probe.handle() && slice.offset == 1024,
                   "an address INSIDE the allocation resolves by range, with the right offset" );
            check( !PHOENIX::VK::AllocationRegistry::instance().tryResolve( base + 4096, slice ), "an address one past the end does not resolve" );
        }
        PHOENIX::VK::BufferSlice gone{};
        check( !PHOENIX::VK::AllocationRegistry::instance().tryResolve( 0xdeadbeef, gone ), "an unregistered address does not resolve" );

        runPrecision<float>( context, "fp32", PHOENIX::DSL::PrecisionCeiling::FP32 );

        if ( caps.shader_float64 )
            runPrecision<double>( context, "fp64", PHOENIX::DSL::PrecisionCeiling::FP64 );
        else
            std::cout << "--- FFTVulkan, fp64: skipped, device does not support shaderFloat64 ---" << std::endl;
    } catch ( const std::exception& e ) {
        std::cout << "  FAIL  unexpected exception: " << e.what() << std::endl;
        failures++;
    }

    std::cout << ( failures == 0 ? "ALL CHECKS PASSED" : "FAILURES: " + std::to_string( failures ) ) << std::endl;
    return failures == 0 ? 0 : 1;
}
