/**
 * @file parser_prelude_tests.cpp
 * @brief Device checks of the Slang prelude (complex, spectral, philox) on every backend present.
 *
 * Each check runs DSL kernels that call the prelude, so the code path is the one production kernels
 * take (emitted skeleton, baked prelude, backend-specific lowering), and compares the result with a
 * host reference in double precision. The CUDA-only PHOENIX_dsl_prelude_test additionally compares the
 * complex ops with thrust and times them; thrust has no Vulkan counterpart.
 */

#include "parser_tests.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "kernel/philox.hpp"

namespace {

/** @brief The device complex and real element types of one precision. */
template <typename R>
struct Precision {
    using Real = R;                                                                  ///< scalar type.
    using Complex = std::conditional_t<std::is_same_v<R, float>, C2, D2>;            ///< POD matching complex<R>.
    static constexpr bool is64 = std::is_same_v<R, double>;                          ///< true for fp64.
    static constexpr PHOENIX::DSL::PrecisionCeiling ceiling =
        is64 ? PHOENIX::DSL::PrecisionCeiling::FP64 : PHOENIX::DSL::PrecisionCeiling::FP32; ///< emit ceiling.
    static constexpr PHOENIX::DSL::VectorType vector =
        is64 ? PHOENIX::DSL::VectorType::Float64 : PHOENIX::DSL::VectorType::Float32;       ///< argument vector type.
    static constexpr const char* name = is64 ? "fp64" : "fp32";                      ///< label.
};

/**
 * @brief Builds a one-element-per-thread config over @p count elements.
 * @param[in] dev [TestDevice&] Device the kernel is emitted for.
 * @param[in] name [const std::string&] Kernel name.
 * @param[in] ceiling [PHOENIX::DSL::PrecisionCeiling] Precision ceiling.
 * @param[in] count [int] Number of elements.
 * @return [PHOENIX::DSL::EmitConfig] The config.
 */
PHOENIX::DSL::EmitConfig linearConfig( TestDevice& dev, const std::string& name,
                                       PHOENIX::DSL::PrecisionCeiling ceiling, int count ) {
    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = name;
    cfg.target = dev.target();
    cfg.ceiling = ceiling;
    cfg.geometry = { count, 1, 0, 0, count };
    return cfg;
}

/** @brief One complex-prelude op: its DSL body line, its output kind and the host reference. */
struct ComplexOp {
    const char* name;                                                                  ///< output matrix and label.
    const char* expression;                                                            ///< DSL right-hand side.
    bool real_output;                                                                  ///< output is a real matrix.
    std::function<std::complex<double>( std::complex<double>, std::complex<double>, double )> reference; ///< host result from (a, b, s).
};

/**
 * @brief The prelude ops compared on the device, mirroring the CUDA harness's op list.
 * @return [std::vector<ComplexOp>] One entry per op.
 */
std::vector<ComplexOp> complexOps() {
    using Z = std::complex<double>;
    return {
        { "add", "cadd(a[i], b[i])", false, []( Z a, Z b, double ) { return a + b; } },
        { "sub", "csub(a[i], b[i])", false, []( Z a, Z b, double ) { return a - b; } },
        { "mul", "cmul(a[i], b[i])", false, []( Z a, Z b, double ) { return a * b; } },
        { "div", "cdiv(a[i], b[i])", false, []( Z a, Z b, double ) { return a / b; } },
        { "mul_op", "a[i] * b[i]", false, []( Z a, Z b, double ) { return a * b; } },
        { "div_op", "a[i] / b[i]", false, []( Z a, Z b, double ) { return a / b; } },
        { "mul_scalar", "cmul_scalar(a[i], s[i])", false, []( Z a, Z, double s ) { return a * s; } },
        { "div_scalar", "cdiv_scalar(a[i], s[i])", false, []( Z a, Z, double s ) { return a / s; } },
        { "add_real", "cadd_real(a[i], s[i])", false, []( Z a, Z, double s ) { return a + s; } },
        { "add_real_l", "cadd_real_l(s[i], a[i])", false, []( Z a, Z, double s ) { return s + a; } },
        { "sub_real", "csub_real(a[i], s[i])", false, []( Z a, Z, double s ) { return a - s; } },
        { "neg", "cneg(a[i])", false, []( Z a, Z, double ) { return -a; } },
        { "conj", "cconj(a[i])", false, []( Z a, Z, double ) { return std::conj( a ); } },
        { "mi_conjugate", "cmi_conjugate(a[i])", false, []( Z a, Z, double ) { return Z( a.imag(), -a.real() ); } },
        { "exp", "cexp(a[i])", false, []( Z a, Z, double ) { return std::exp( a ); } },
        { "sqrt", "csqrt(a[i])", false, []( Z a, Z, double ) { return std::sqrt( a ); } },
        { "abs2", "cabs2(a[i])", true, []( Z a, Z, double ) { return Z( std::norm( a ), 0.0 ); } },
        { "abs", "cabs(a[i])", true, []( Z a, Z, double ) { return Z( std::abs( a ), 0.0 ); } },
        { "arg", "carg(a[i])", true, []( Z a, Z, double ) { return Z( std::arg( a ), 0.0 ); } },
    };
}

template <typename R>
/**
 * @brief Runs every complex-prelude op in one kernel at one precision and compares with the host.
 * Edge cases (zeros, axes, unit and tiny values, magnitudes up to 40) lead the input, followed by
 * pseudo-random values; the divisor is never zero.
 * @tparam R [typename] float or double.
 * @param[in] dev [TestDevice&] Device the kernel is compiled and launched on.
 */
void complexOpsAt( TestDevice& dev ) {
    using P = Precision<R>;
    using C = typename P::Complex;
    const int n = 1024;
    const std::vector<ComplexOp> ops = complexOps();

    std::string source = "-- Input --\na : complex64 | complex32 & matrix\nb : complex64 | complex32 & matrix\n"
                         "s : float64 | float32 & matrix\n-- Output --\n";
    for ( const ComplexOp& op : ops )
        source += std::string( "o_" ) + op.name + ( op.real_output ? " : float64 | float32 & matrix\n"
                                                                   : " : complex64 | complex32 & matrix\n" );
    source += "-- Kernel --\n";
    for ( const ComplexOp& op : ops ) source += std::string( "    o_" ) + op.name + "[i] = " + op.expression + ";\n";

    const PHOENIX::DSL::EmitConfig cfg = linearConfig( dev, "prelude_complex", P::ceiling, n );
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( source, cfg.kernel_name, cfg );

    const std::complex<double> edge[] = { { 0, 0 }, { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 }, { 1, 1 }, { 1, -1 },
                                          { -1, 1 }, { -1, -1 }, { 0.5, 0.5 }, { -0.5, 0.5 }, { 1e-6, 1e-6 },
                                          { 40, 40 }, { 0.001, -40 } };
    const int edge_count = int( sizeof( edge ) / sizeof( edge[0] ) );
    std::vector<C> a( n ), b( n );
    std::vector<R> s( n );
    std::srand( 1234 );
    const auto randomIn = []( double span ) { return double( std::rand() % 20001 ) / 20000.0 * 2.0 * span - span; };
    for ( int i = 0; i < n; ++i ) {
        std::complex<double> za = i < edge_count ? edge[i] : std::complex<double>( randomIn( 5 ), randomIn( 5 ) );
        std::complex<double> zb = i < edge_count ? edge[( i * 7 + 3 ) % edge_count] : std::complex<double>( randomIn( 5 ), randomIn( 5 ) );
        if ( zb == std::complex<double>( 0, 0 ) ) zb = { 0.5, 0.5 };
        a[i] = { R( za.real() ), R( za.imag() ) };
        b[i] = { R( zb.real() ), R( zb.imag() ) };
        s[i] = R( 0.0001 + double( std::rand() % 4001 ) / 4000.0 ) * ( i % 2 ? R( -1 ) : R( 1 ) );
    }

    DeviceBuffer a_dev( dev, a, "a" ), b_dev( dev, b, "b" ), s_dev( dev, s, "s" );
    std::map<std::string, void*> matrices = { { "a", a_dev.ptr() }, { "b", b_dev.ptr() }, { "s", s_dev.ptr() } };
    std::map<std::string, std::unique_ptr<DeviceBuffer>> outputs;
    for ( const ComplexOp& op : ops ) {
        outputs[op.name] = std::make_unique<DeviceBuffer>( dev, n * ( op.real_output ? sizeof( R ) : sizeof( C ) ), op.name );
        outputs[op.name]->fill( 0x5A );
        matrices[std::string( "o_" ) + op.name] = outputs[op.name]->ptr();
    }
    runKernel( dev, k, cfg.kernel_name, matrices, n, {}, ( n + 255 ) / 256 );

    const double tol = P::is64 ? 1e-13 : 1e-5;
    for ( const ComplexOp& op : ops ) {
        double worst = 0.0;
        bool finite = true;
        std::vector<C> got_c;
        std::vector<R> got_r;
        if ( op.real_output ) got_r = outputs[op.name]->template download<R>( n );
        else got_c = outputs[op.name]->template download<C>( n );
        for ( int i = 0; i < n; ++i ) {
            const std::complex<double> want = op.reference( { double( a[i].re ), double( a[i].im ) },
                                                             { double( b[i].re ), double( b[i].im ) }, double( s[i] ) );
            const std::complex<double> got = op.real_output ? std::complex<double>( double( got_r[i] ), 0.0 )
                                                            : std::complex<double>( double( got_c[i].re ), double( got_c[i].im ) );
            if ( !std::isfinite( got.real() ) || !std::isfinite( got.imag() ) ) finite = false;
            const double scale = std::string( op.name ) == "arg" ? 1.0 : std::max( std::abs( want ), 1e-300 );
            worst = std::max( worst, std::abs( got - want ) / scale );
        }
        std::printf( "  %-4s %-13s worst error %.3e\n", P::name, op.name, worst );
        CHECK( finite && worst <= tol, ( std::string( "prelude complex " ) + op.name + " " + P::name + " matches the host" ).c_str() );
    }
}

template <typename R>
/**
 * @brief Compares ssfm_kx and ssfm_ky with the wave-number formula on a full grid.
 * The fp64 tolerance of 1e-14 pins pi to double precision (phx_pi); an fp32-rounded pi gives 3e-8.
 * @tparam R [typename] float or double.
 * @param[in] dev [TestDevice&] Device the kernel is compiled and launched on.
 */
void spectralAt( TestDevice& dev ) {
    using P = Precision<R>;
    const int N = 64;
    const int count = N * N;
    const R dx = R( 0.7 ), dy = R( 0.4 );
    const std::string source =
        "-- Input --\ndx : float64 | float32\ndy : float64 | float32\n"
        "-- Output --\no_kx : float64 | float32 & matrix\no_ky : float64 | float32 & matrix\n"
        "-- Kernel --\n    o_kx[i] = ssfm_kx(i, row_stride, dx);\n    o_ky[i] = ssfm_ky(i, row_stride, stage_stride, dy);\n";
    PHOENIX::DSL::EmitConfig cfg = linearConfig( dev, "prelude_spectral", P::ceiling, count );
    cfg.geometry = { N, N, 0, 0, N };
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( source, cfg.kernel_name, cfg );

    DeviceBuffer kx_dev( dev, count * sizeof( R ), "kx" ), ky_dev( dev, count * sizeof( R ), "ky" );
    const R steps[2] = { dx, dy };
    runKernel( dev, k, cfg.kernel_name, { { "o_kx", kx_dev.ptr() }, { "o_ky", ky_dev.ptr() } }, count,
               { { P::vector, toBytes( steps, sizeof( steps ) ) } }, ( count + 255 ) / 256 );
    const std::vector<R> kx = kx_dev.template download<R>( count );
    const std::vector<R> ky = ky_dev.template download<R>( count );

    const double tol = P::is64 ? 1e-14 : 2e-6;
    double worst = 0.0;
    const auto wave = []( int index, double step ) {
        const int m = index <= N / 2 ? index : index - N;
        return 2.0 * 3.14159265358979323846 * m / ( N * step );
    };
    for ( int r = 0; r < N; ++r )
        for ( int c = 0; c < N; ++c ) {
            const int i = r * N + c;
            const double want_x = wave( c, double( dx ) ), want_y = wave( r, double( dy ) );
            worst = std::max( { worst, std::abs( double( kx[i] ) - want_x ) / std::max( std::abs( want_x ), 1.0 ),
                                std::abs( double( ky[i] ) - want_y ) / std::max( std::abs( want_y ), 1.0 ) } );
        }
    std::printf( "  %-4s ssfm_kx/ssfm_ky worst error %.3e\n", P::name, worst );
    CHECK( worst <= tol, ( std::string( "prelude ssfm_kx/ssfm_ky " ) + P::name + " match the wave-number formula" ).c_str() );
}

template <typename R>
/**
 * @brief Checks the Philox noise kernels against the host Philox core, plus the Gaussian-kernel helpers.
 * The Philox words are integer arithmetic, so the uniform stream must match the host exactly up to the
 * amplitude multiply; the Gaussian stream additionally exercises log, sin and cos in the working precision.
 * The fp64 Gaussian tolerance of 1e-13 pins the phase to double precision (an fp32-rounded 2*pi gives 2e-7).
 * @tparam R [typename] float or double.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void rngAt( TestDevice& dev ) {
    using P = Precision<R>;
    using C = typename P::Complex;
    const int n = 4096;
    const int seed = 20260, step = 7;
    const R amps[2] = { R( 0.75 ), R( 1.25 ) };
    const std::int32_t ints[2] = { seed, step };
    const std::string kernels_dir = std::string( PHOENIX_KERNELS_DIR ) + "/";

    for ( const bool gaussian : { false, true } ) {
        const std::string name = gaussian ? "rng_gaussian" : "rng_uniform";
        const PHOENIX::DSL::EmitConfig cfg = linearConfig( dev, name, P::ceiling, n );
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( readFile( kernels_dir + name + ".dsl" ), name, cfg );
        DeviceBuffer buffer( dev, n * sizeof( C ), "noise" );
        buffer.fill( 0 );
        runKernel( dev, k, name, { { "buffer", buffer.ptr() } }, n,
                   { { PHOENIX::DSL::VectorType::Int32, toBytes( ints, sizeof( ints ) ) },
                     { P::vector, toBytes( amps, sizeof( amps ) ) } },
                   ( n + 255 ) / 256 );
        const std::vector<C> got = buffer.template download<C>( n );

        double worst = 0.0;
        for ( int i = 0; i < n; ++i ) {
            const PHOENIX::Rng::PhiloxCounter w = PHOENIX::Rng::philox4x32_10(
                { std::uint32_t( i ), 0u, std::uint32_t( step ), 0u }, { std::uint32_t( seed ), 0u } );
            const double u0 = double( ( w.c0 >> 8 ) + 1u ) / 16777216.0;
            const double u1 = double( ( w.c1 >> 8 ) + 1u ) / 16777216.0;
            double want_re, want_im;
            if ( gaussian ) {
                const double r = std::sqrt( -2.0 * std::log( u0 ) );
                want_re = r * std::cos( 6.283185307179586 * u1 ) * double( amps[0] );
                want_im = r * std::sin( 6.283185307179586 * u1 ) * double( amps[1] );
            } else {
                want_re = ( 2.0 * u0 - 1.0 ) * double( amps[0] );
                want_im = ( 2.0 * u1 - 1.0 ) * double( amps[1] );
            }
            const double scale = 1.0 + std::max( std::abs( want_re ), std::abs( want_im ) );
            worst = std::max( { worst, std::abs( double( got[i].re ) - want_re ) / scale,
                                std::abs( double( got[i].im ) - want_im ) / scale } );
        }
        const double tol = gaussian ? ( P::is64 ? 1e-13 : 2e-5 ) : ( P::is64 ? 1e-12 : 1e-6 );
        std::printf( "  %-4s %-12s worst error vs host Philox %.3e\n", P::name, name.c_str(), worst );
        CHECK( worst <= tol, ( std::string( "prelude " ) + name + " " + P::name + " matches the host Philox stream" ).c_str() );
    }

    const R sigma = R( 1.7 );
    const std::string helper_source =
        "-- Input --\nsigma : float64 | float32\n"
        "-- Output --\no_weight : float64 | float32 & matrix\no_gain : float64 | float32 & matrix\n"
        "-- Kernel --\n    o_weight[i] = Rng::gaussianKernelWeight(sigma, int(i) % 9 - 4);\n"
        "    o_gain[i] = Rng::gaussianKernelGain(sigma);\n";
    const PHOENIX::DSL::EmitConfig cfg = linearConfig( dev, "prelude_gaussian_kernel", P::ceiling, 64 );
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( helper_source, cfg.kernel_name, cfg );
    DeviceBuffer weight( dev, 64 * sizeof( R ), "weight" ), gain( dev, 64 * sizeof( R ), "gain" );
    runKernel( dev, k, cfg.kernel_name, { { "o_weight", weight.ptr() }, { "o_gain", gain.ptr() } }, 64,
               { { P::vector, toBytes( &sigma, sizeof( sigma ) ) } }, 1 );
    const std::vector<R> w = weight.template download<R>( 64 );
    const std::vector<R> g = gain.template download<R>( 64 );
    const int radius = std::max( 1, int( std::ceil( 3.0 * double( sigma ) ) ) );
    double sum = 0.0, sumsq = 0.0;
    for ( int j = -radius; j <= radius; ++j ) {
        const double wj = std::exp( -0.5 * j * j / ( double( sigma ) * double( sigma ) ) );
        sum += wj;
        sumsq += wj * wj;
    }
    const double want_gain = std::sqrt( sumsq ) / sum;
    double worst = 0.0;
    for ( int i = 0; i < 64; ++i ) {
        const int j = i % 9 - 4;
        const double want_w = std::exp( -0.5 * j * j / ( double( sigma ) * double( sigma ) ) );
        worst = std::max( { worst, std::abs( double( w[i] ) - want_w ), std::abs( double( g[i] ) - want_gain ) } );
    }
    std::printf( "  %-4s gaussianKernelWeight/Gain worst error %.3e\n", P::name, worst );
    CHECK( worst <= ( P::is64 ? 1e-13 : 2e-6 ), ( std::string( "prelude gaussian kernel weight and gain " ) + P::name ).c_str() );
}

}

template <typename R>
/**
 * @brief Checks the elementary functions on the argument shapes a user kernel may pass: a float2 and a
 * double2 vector, an int literal and a mixed (float, int) pow.
 * On Vulkan these calls are remapped to the phx_* overloads, which must accept every argument the native
 * functions do: a vector or an int argument must not become ambiguous or unmatched, and a double2 must go
 * through the portable double functions. The host evaluates the same expressions in double precision.
 * @tparam R [typename] float or double.
 * @param[in] dev [TestDevice&] Device the kernel is compiled and launched on.
 */
static void mathOverloadsAt( TestDevice& dev ) {
    using P = Precision<R>;
    const int n = 256;
    const std::string source =
        "-- Input --\nx : float64 | float32 & matrix\n-- Output --\n"
        "f2x : float64 | float32 & matrix\nf2y : float64 | float32 & matrix\n"
        "d2x : float64 | float32 & matrix\nd2y : float64 | float32 & matrix\n"
        "ie : float64 | float32 & matrix\nmp : float64 | float32 & matrix\n"
        "-- Kernel --\n"
        "    var f = sin(float2(float(x[i]), 1.0f));\n"
        "    f2x[i] = f.x; f2y[i] = f.y;\n"
        "    var d = exp(double2(double(x[i]) * 0.5, 2.0lf));\n"
        "    d2x[i] = d.x; d2y[i] = d.y;\n"
        "    ie[i] = exp(1) + cos(2);\n"
        "    mp[i] = pow(x[i], 2) + atan2(x[i], 3);\n";
    const PHOENIX::DSL::EmitConfig cfg = linearConfig( dev, "prelude_math_overloads", P::ceiling, n );
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( source, cfg.kernel_name, cfg );

    std::vector<R> x( n );
    for ( int i = 0; i < n; ++i ) x[i] = R( 0.01 * i - 1.0 );
    DeviceBuffer x_dev( dev, x, "x" );
    const char* names[] = { "f2x", "f2y", "d2x", "d2y", "ie", "mp" };
    std::map<std::string, void*> matrices = { { "x", x_dev.ptr() } };
    std::map<std::string, std::unique_ptr<DeviceBuffer>> out;
    for ( const char* nm : names ) {
        out[nm] = std::make_unique<DeviceBuffer>( dev, n * sizeof( R ), nm );
        out[nm]->fill( 0x5A );
        matrices[nm] = out[nm]->ptr();
    }
    runKernel( dev, k, cfg.kernel_name, matrices, n, {}, ( n + 255 ) / 256 );

    const double tol_native_sin = 1e-4; // the native fp32 sin on Vulkan is only accurate to about 1e-5 absolute
    const double tol_f32 = 2e-6, tol_hi = P::is64 ? 1e-12 : 2e-6;
    const auto worstOf = [&]( const char* nm, const std::function<double( double )>& ref, double tol, const char* label ) {
        const std::vector<R> got = out[nm]->template download<R>( n );
        double worst = 0.0;
        for ( int i = 0; i < n; ++i ) {
            const double want = ref( double( x[i] ) );
            worst = std::max( worst, std::abs( double( got[i] ) - want ) / std::max( std::abs( want ), 1e-3 ) );
            if ( !std::isfinite( double( got[i] ) ) ) worst = 1e300;
        }
        std::printf( "  %-4s %-4s worst error %.3e\n", P::name, nm, worst );
        CHECK( worst <= tol, ( std::string( "prelude math " ) + label + " " + P::name + " matches the host" ).c_str() );
    };
    worstOf( "f2x", []( double v ) { return std::sin( double( float( v ) ) ); }, tol_native_sin, "sin(float2).x" );
    worstOf( "f2y", []( double ) { return std::sin( 1.0 ); }, tol_native_sin, "sin(float2).y" );
    worstOf( "d2x", []( double v ) { return std::exp( v * 0.5 ); }, tol_hi, "exp(double2).x" );
    worstOf( "d2y", []( double ) { return std::exp( 2.0 ); }, tol_hi, "exp(double2).y" );
    worstOf( "ie", []( double ) { return std::exp( 1.0 ) + std::cos( 2.0 ); }, tol_f32, "exp(int) + cos(int)" );
    worstOf( "mp", []( double v ) { return std::pow( v, 2.0 ) + std::atan2( v, 3.0 ); }, tol_hi * 50, "pow(real, int) + atan2(real, int)" );
}

/**
 * @brief Runs the complex-prelude ops at fp32 and fp64 against the host.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void devicePreludeComplex( TestDevice& dev ) {
    std::printf( "-- device: prelude complex ops vs host --\n" );
    complexOpsAt<float>( dev );
    complexOpsAt<double>( dev );
}

/**
 * @brief Runs the argument-shape checks of the elementary functions at fp32 and fp64.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void devicePreludeMath( TestDevice& dev ) {
    std::printf( "-- device: prelude math overloads (vector, int, double2) --\n" );
    mathOverloadsAt<float>( dev );
    mathOverloadsAt<double>( dev );
}

/**
 * @brief Runs the spectral prelude at fp32 and fp64 against the wave-number formula.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void devicePreludeSpectral( TestDevice& dev ) {
    std::printf( "-- device: prelude spectral wave numbers --\n" );
    spectralAt<float>( dev );
    spectralAt<double>( dev );
}

/**
 * @brief Runs the Philox prelude at fp32 and fp64 against the host Philox core.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void devicePreludeRng( TestDevice& dev ) {
    std::printf( "-- device: prelude Philox noise --\n" );
    rngAt<float>( dev );
    rngAt<double>( dev );
}
