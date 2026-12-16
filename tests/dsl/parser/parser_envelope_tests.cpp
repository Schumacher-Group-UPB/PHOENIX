/**
 * @file parser_envelope_tests.cpp
 * @brief Device-vs-host parity of the generated envelope helper for operator chains.
 *
 * A host `Envelope` is built through the same calls the CLI parser makes, its chain is
 * described as a `DSL::EnvSlotSpec` by the production `System::envelopeComputeSpec`, the `phx_env_<slot>` helper is emitted and run on the
 * device at several times, and every cell is compared with `Envelope::calculate()`. A temporal
 * chain carries its per-term temporal factors into the helper, so both sides must agree on
 * `chain(x, t)`; a separable chain carries none, so both sides yield its spatial part `S(x)`.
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

#include "dsl/envelope_emitter.hpp"
#include "system/definition/envelope_compute.hpp"
#include "system/envelope.hpp"

namespace {

using PHOENIX::Envelope;

/**
 * @brief The production spec of a finalized chain, built by `System::envelopeComputeSpec`.
 * The envelope is switched to `compute device` first, so a separable chain (cached in a run) is
 * inlined too and its spatial part reaches the helper; a temporal chain is inlined either way.
 * @param[in,out] e [Envelope&] Finalized chain without file-loaded components; its compute mode is set to `Device`.
 * @param[in] elem [PHOENIX::DSL::VectorType] Element type of the slot.
 * @param[in] ceiling [PHOENIX::DSL::PrecisionCeiling] Precision ceiling the spec is resolved at.
 * @return [PHOENIX::DSL::EnvSlotSpec] One inlined layer holding every term; temporal factors only for a temporal chain.
 */
PHOENIX::DSL::EnvSlotSpec chainSpec( Envelope& e, PHOENIX::DSL::VectorType elem, PHOENIX::DSL::PrecisionCeiling ceiling ) {
    e.compute_mode = Envelope::ComputeMode::Device;
    PHOENIX::DSL::EnvSlotSpec s;
    const bool ok = PHOENIX::System::envelopeComputeSpec( e, "pump", { elem }, ceiling, s );
    CHECK( ok && s.elem == elem && s.layers.size() == 1 && s.layers[0].inline_layer,
           "envelopeComputeSpec describes the chain as one inlined layer" );
    return s;
}

/** @brief One parity case: a label, the chain builder and whether the chain must be temporal. */
struct ChainCase {
    const char* name;                         ///< label.
    std::function<void( Envelope& )> build;   ///< adds the terms (finalizeLayers() is called by the runner).
    bool temporal;                            ///< expected isTemporalChain().
};

/**
 * @brief The chains compared on the device.
 * @return [std::vector<ChainCase>] Temporal chains exercising every temporal kind and the
 * time-dependent combine operators, and separable chains exercising the remaining operators and modifiers.
 */
std::vector<ChainCase> chainCases() {
    return {
        { "lattice add, sech max gauss(t)",
          []( Envelope& e ) {
              e.addSpacial( 30, 30, 30, 0, 0, 4, "lattice", "add", "none" );
              e.addTemporal( 0, 1, 0, "constant" );
              e.addSpacial( 1, 50, 50, 0, 0, 8, "sech", "max", "none" );
              e.addTemporal( 20, 10, 1, "gauss" );
          },
          true },
        { "gauss add cos(t), sech subtract+conjugate iexp(t)",
          []( Envelope& e ) {
              e.addSpacial( 2, 10, 12, 3, -2, 1, "gauss", "add", "1", 0.2, -0.1 );
              e.addTemporal( 5, 8, 0.7, "cos" );
              e.addSpacial( 1.5, 20, 20, -4, 1, 2, "sech", "subtract+conjugate", "none", -0.3, 0.05 );
              e.addTemporal( 10, 6, 0.4, "iexp" );
          },
          true },
        { "lorentz add, disk average+imag gauss(t)*cos(t), ring gauss min",
          []( Envelope& e ) {
              e.addSpacial( 3, 15, 15, 0, 0, 1, "lorentz", "add", "none" );
              e.addSpacial( 2, 25, 25, 2, 2, 1, "disk", "average+complex+imag", "none" );
              e.addTemporal( 12, 9, 1, "gauss" );
              e.addTemporal( 0, 30, 0.2, "cos" );
              e.addSpacial( 0.5, 8, 8, -5, 5, 1, "gauss+ring", "min", "2" );
          },
          true },
        { "separable: divide, multiply+complex, average, real, adaptive, replace",
          []( Envelope& e ) {
              e.addSpacial( 3, 20, 20, 0, 0, 1, "gauss", "add", "none" );
              e.addSpacial( 2, 30, 30, 1, -1, 1, "lorentz", "divide", "none" );
              e.addSpacial( 2, 15, 15, 0, 3, 2, "parabola", "multiply+complex", "none" );
              e.addSpacial( 1, 35, 35, 0, 0, 1, "sinc", "average", "1" );
              e.addSpacial( 0.7, 10, 10, 2, 0, 1, "exp", "add+real", "none", 0.4, 0.0 );
              e.addSpacial( 0.3, 12, 12, 0, 0, 1, "cross", "adaptive+add", "none" );
              e.addSpacial( 0.9, 40, 40, 0, 0, 1, "gauss+outerExponent", "max", "none" );
          },
          false },
        { "separable: replace then subtract, shared gauss(t)",
          []( Envelope& e ) {
              e.addSpacial( 5, 10, 10, 0, 0, 1, "gauss", "add", "none" );
              e.addSpacial( 4, 20, 20, 0, 0, 2, "sech", "replace", "none" );
              e.addTemporal( 15, 5, 1, "gauss" );
              e.addSpacial( 1, 12, 12, 3, 3, 1, "gauss+normalize", "subtract", "none" );
              e.addTemporal( 15, 5, 1, "gauss" );
          },
          false },
    };
}

template <typename R>
/**
 * @brief Runs every chain case on the device at one precision and compares with the host.
 * The error is relative to the largest host value. The fp64 helper bakes its constants as `lf`
 * literals, so it agrees with the fp64 host to rounding (1e-12 leaves room for the transcendental
 * functions); the fp32 helper is bounded by single-precision rounding (2e-6).
 * @tparam R [typename] float or double.
 * @param[in] dev [TestDevice&] Device the helper kernel is compiled and launched on.
 */
void chainParityAt( TestDevice& dev ) {
    constexpr bool is64 = std::is_same_v<R, double>;
    using C = std::conditional_t<is64, D2, C2>;
    const PHOENIX::DSL::VectorType elem = is64 ? PHOENIX::DSL::VectorType::Complex64 : PHOENIX::DSL::VectorType::Complex32;
    const char* label = is64 ? "fp64" : "fp32";

    const int N = 64;
    const int M = N * N;
    const double L = 100.0;
    const double d = L / double( N - 1 );
    PHOENIX::DSL::EnvGeometry geo;
    geo.L_x = L;
    geo.L_y = L;
    geo.dx = d;
    geo.dy = d;
    geo.N_c = N;
    geo.N_r = N;
    geo.halo = 0;
    geo.row_offset = N;
    geo.stage_stride = M;
    const Envelope::Dimensions dim( N, N, L, L, d, d );

    DeviceBuffer origin( dev, std::vector<std::int32_t>{ 0, 0 }, "origin" );
    DeviceBuffer out( dev, size_t( M ) * sizeof( C ), "env" );

    for ( const ChainCase& cc : chainCases() ) {
        Envelope e;
        cc.build( e );
        e.finalizeLayers( std::string(), false );
        CHECK( e.isChain() && e.isTemporalChain() == cc.temporal,
               ( std::string( "chain classification: " ) + cc.name ).c_str() );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "env_chain";
        cfg.target = dev.target();
        cfg.ceiling = is64 ? PHOENIX::DSL::PrecisionCeiling::FP64 : PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { M, 1, 0, 0, M };
        cfg.env_geometry = geo;
        cfg.env_prelude = PHOENIX::DSL::emitEnvelopeFunction( chainSpec( e, elem, cfg.ceiling ), geo, elem );

        PHOENIX::DSL::DslSource src;
        src.inputs.push_back( { PHOENIX::DSL::kEnvelopeOriginBinding, { PHOENIX::DSL::VectorType::Int32 }, false } );
        src.scalars.push_back( { "t", { PHOENIX::DSL::VectorType::Float64, PHOENIX::DSL::VectorType::Float32 } } );
        src.outputs.push_back( { "env", { PHOENIX::DSL::VectorType::Complex64, PHOENIX::DSL::VectorType::Complex32 }, false } );
        src.body = "env[i] = " + PHOENIX::DSL::envelopeCallExpression( "pump", "i" ) + ";\n";
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, cfg );

        double worst = 0.0;
        for ( const double t : { 0.0, 12.5, 20.0, 31.0 } ) {
            out.fill( 0x5A );
            const R tr = R( t );
            const PHOENIX::DSL::VectorType tt = is64 ? PHOENIX::DSL::VectorType::Float64 : PHOENIX::DSL::VectorType::Float32;
            runKernel( dev, k, cfg.kernel_name, { { PHOENIX::DSL::kEnvelopeOriginBinding, origin.ptr() }, { "env", out.ptr() } },
                       size_t( M ), { { tt, toBytes( &tr, sizeof( tr ) ) } }, ( M + 255 ) / 256 );
            const std::vector<C> got = out.template download<C>( size_t( M ) );

            std::vector<PHOENIX::Type::complex> want( static_cast<std::size_t>( M ) );
            e.cache.resize( std::size_t( e.size() ) );
            e.calculate( want.data(), 0, dim, 0.0, true, t );
            double scale = 1e-300;
            for ( const auto& w : want ) scale = std::max( scale, double( std::abs( w ) ) );
            for ( int i = 0; i < M; ++i ) {
                const std::complex<double> g( double( got[std::size_t( i )].re ), double( got[std::size_t( i )].im ) );
                const std::complex<double> w( PHOENIX::Math::real( want[std::size_t( i )] ), PHOENIX::Math::imag( want[std::size_t( i )] ) );
                const double err = std::isfinite( g.real() ) && std::isfinite( g.imag() ) ? std::abs( g - w ) / scale : 1e300;
                worst = std::max( worst, err );
            }
        }
        std::printf( "  %s %-72s worst error %.3e\n", label, cc.name, worst );
        CHECK( worst <= ( is64 ? 1e-12 : 2e-6 ),
               ( std::string( "device chain helper matches the host: " ) + cc.name + " " + label ).c_str() );
    }
}

}

void deviceEnvelopeChain( TestDevice& dev ) {
    std::printf( "\n-- device: envelope operator chains vs host --\n" );
    chainParityAt<double>( dev );
    chainParityAt<float>( dev );
}
