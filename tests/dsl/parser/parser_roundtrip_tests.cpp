/**
 * @file parser_roundtrip_tests.cpp
 * @brief Device round-trips: gp_scalar, summation, datatype, DeviceArguments and utility-kernel compilation through slangc and NVRTC.
 */

#include "parser_tests.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dsl/emitter.hpp"
#include "dsl/fused_emitter.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/parser.hpp"
#include "dsl/slang_frontend.hpp"
#include "dsl/stencil_emitter.hpp"
#include "dsl/substitution.hpp"
#include "dsl/summation_emitter.hpp"
#include "backend/device_arguments.hpp"
#include "backend/reduce_types.hpp"
#include "solver/iterator/step_plan.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/system_document.hpp"
#include "system/definition/kernel_binding.hpp"
#include "systems_gen.hpp"

#ifdef PHOENIX_BACKEND_CUDA
    #include "backend/cuda/jit_compiler.hpp"
    #include "backend/cuda/nvrtc/nvrtc.hpp"
#endif

#ifdef PHOENIX_BACKEND_CUDA

template <typename T>
/**
 * @brief Maximum relative difference over the interior of two padded complex outputs.
 * @param[in] a [const T*] First padded complex output.
 * @param[in] b [const T*] Second padded complex output.
 * @param[in] n [int] Interior edge length in cells.
 * @param[in] row_offset [int] Padded row stride in elements.
  * @return [double] Largest relative difference over the interior cells.
 */
static double maxRelDiffC( const T* a, const T* b, int n, int row_offset ) {
    double m = 0.0;
    for ( int r = 0; r < n; ++r )
        for ( int c = 0; c < n; ++c ) {
            const size_t i = size_t( row_offset ) * ( r + 1 ) + 1 + c;
            const double ar = double( a[i].re ), ai = double( a[i].im );
            const double br = double( b[i].re ), bi = double( b[i].im );
            const double den = std::max( { std::abs( br ), std::abs( bi ), 1e-30 } );
            m = std::max( { m, std::abs( ar - br ) / den, std::abs( ai - bi ) / den } );
        }
    return m;
}

/**
 * @brief Compiles an emitted kernel to SPIR-V, with no Vulkan device involved.
 * The Vulkan backend reuses the DSL bodies and skeleton verbatim, so this guards
 * that shared path against a fork.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] k [const PHOENIX::DSL::DslKernel&] Emitted kernel to compile.
 * @param[in] label [const std::string&] Name reported with the result.
 */
static void checkSpirV( const Device& dev, const PHOENIX::DSL::DslKernel& k, const std::string& label ) {
    try {
        const PHOENIX::DSL::SlangOutput out =
            PHOENIX::DSL::runSlang( k, makeToolchain( dev ), PHOENIX::DSL::SlangTarget::SpirV );
        CHECK( !out.spirv.empty(), ( label + " emits SPIR-V" ).c_str() );
    } catch ( const std::exception& e ) {
        const std::string m = label + " SPIR-V: " + e.what();
        CHECK( false, m.c_str() );
    }
}

/**
 * @brief Compares the emitted gp_scalar kernel with the spike body reference.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] k_unbaked [const PHOENIX::DSL::DslKernel&] Kernel emitted with runtime parameters.
 * @param[in] k_baked [const PHOENIX::DSL::DslKernel&] Kernel emitted with the parameters baked in as constants.
 * @param[in] n [int] Interior edge length in cells.
 */
void roundTripGpScalar( const Device& dev, const PHOENIX::DSL::DslKernel& k_unbaked,
                               const PHOENIX::DSL::DslKernel& k_baked, int n ) {
    std::printf( "-- device: gp_scalar round-trip (N=%d) --\n", n );
    const int halo = 1;
    const size_t padded = size_t( n + 2 * halo ) * ( n + 2 * halo );
    const int grid = ( n * n + 255 ) / 256;

    CompiledKernel ck_unbaked = compileKernel( dev, k_unbaked, "parser_gp_scalar_unbaked" );
    CompiledKernel ck_baked = compileKernel( dev, k_baked, "parser_gp_scalar_baked" );
    PHOENIX::DSL::DslKernel ref_meta;
    ref_meta.entry_name = "spike_gp_scalar";
    ref_meta.source = readFile( PHOENIX_SPIKE_REF_CU );
    CompiledKernel ck_ref = compileKernel( dev, ref_meta, "parser_ref_gp_scalar", true );

    void* in_dev = nullptr;
    void* out_unbaked = nullptr;
    void* out_baked = nullptr;
    void* out_ref = nullptr;
    void* params_dev = nullptr;
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_unbaked, padded * sizeof( C2 ) ), "malloc out_unbaked" );
    cudaCheck( cudaMalloc( &out_baked, padded * sizeof( C2 ) ), "malloc out_baked" );
    cudaCheck( cudaMalloc( &out_ref, padded * sizeof( C2 ) ), "malloc out_ref" );
    cudaCheck( cudaMalloc( &params_dev, 7 * sizeof( float ) ), "malloc params" );

    const float kParams[7] = { 1.0f, -0.5f, 1.0f, 1.0f, 1.0f, 3e-06f, 0.15f };
    std::vector<C2> host_in( padded );
    std::srand( 1234 );
    for ( C2& c : host_in ) {
        c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
    cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );
    cudaCheck( cudaMemcpy( params_dev, kParams, 7 * sizeof( float ), cudaMemcpyHostToDevice ), "copy params" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    {
        std::vector<std::uint8_t> bytes( sizeof( float ) * 7 );
        std::memcpy( bytes.data(), kParams, sizeof( float ) * 7 );
        args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );
    }

    OwnedArgVectors owned_unbaked, owned_baked;
    auto plan_unbaked = makeLaunchPlan( k_unbaked, { { "in_wf", in_dev }, { "out_wf", out_unbaked } }, padded, args, owned_unbaked );
    launch( ck_unbaked.module, ck_unbaked.entry.c_str(), grid, plan_unbaked.pointers() );

    auto plan_baked = makeLaunchPlan( k_baked, { { "in_wf", in_dev }, { "out_wf", out_baked } }, padded, {}, owned_baked );
    launch( ck_baked.module, ck_baked.entry.c_str(), grid, plan_baked.pointers() );

    int geom[5] = { n, n, halo, 0, n + 2 * halo };
    float phys[7];
    std::memcpy( phys, kParams, sizeof( phys ) );
    std::vector<void*> ref_ptrs;
    SlangBuffer sbin{ in_dev, padded }, sbout{ out_ref, padded }, sbparams{ params_dev, 7 };
    ref_ptrs = { &sbin, &sbout, &sbparams, &geom[0], &geom[1], &geom[2], &geom[3], &geom[4],
                 &phys[0], &phys[1], &phys[2], &phys[3], &phys[4], &phys[5], &phys[6] };
    launch( ck_ref.module, "spike_gp_scalar", grid, ref_ptrs.data() );

    cudaCheck( cudaDeviceSynchronize(), "sync round-trip" );
    cudaCheck( cudaMemcpy( host_in.data(), out_unbaked, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull unbaked" );
    std::vector<C2> host_baked( padded ), host_ref( padded );
    cudaCheck( cudaMemcpy( host_baked.data(), out_baked, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull baked" );
    cudaCheck( cudaMemcpy( host_ref.data(), out_ref, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull ref" );

    const double d_ub = maxRelDiffC( host_in.data(), host_ref.data(), n, n + 2 * halo );
    const double d_bk = maxRelDiffC( host_baked.data(), host_ref.data(), n, n + 2 * halo );
    const double d_bb = maxRelDiffC( host_in.data(), host_baked.data(), n, n + 2 * halo );
    std::printf( "  parser(unbaked)  vs spike-reference : %.3e\n", d_ub );
    std::printf( "  parser(baked)    vs spike-reference : %.3e\n", d_bk );
    std::printf( "  parser(baked)    vs parser(unbaked) : %.3e\n", d_bb );
    CHECK( d_ub < 1e-6, "unbaked parser kernel matches the reference" );
    CHECK( d_bk < 1e-6, "baked parser kernel matches the reference" );

    cudaFree( in_dev );
    cudaFree( out_unbaked );
    cudaFree( out_baked );
    cudaFree( out_ref );
    cudaFree( params_dev );
}

/**
 * @brief Relative tolerance for comparisons against independently written CUDA.
 * 4 ULP of fp32 absorbs the FMA-contraction differences between two authorings of
 * the same algebra while still catching a real divergence, which is far larger.
 */
static constexpr double kAotUlpTol = 4.0 * 1.1920929e-7;

/**
 * @brief Hand-written CUDA reference for the AOT scalar branch at an arbitrary halo.
 * Mirrors the AOT @c gp_scalar branch (scalar, non-reservoir) bit-for-bit, including
 * the subgrid-index mapping for an arbitrary current halo, which the spike's ch = 0
 * never covered.
 */
static const char* kRefScalarCu = R"CUF(struct C2f { float re; float im; };
extern "C" __global__ void ref_scalar( int /*i*/, int N_c, int N_r, int halo, int ch, int row_offset,
    const C2f* __restrict__ in, C2f* __restrict__ out,
    float m_eff_scaled, float m2_over_dx2_p_dy2, float one_over_dy2, float one_over_dx2,
    float one_over_h_bar_s, float g_c, float gamma_c ) {
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i0 >= ( N_c + 2 * ch ) * ( N_r + 2 * ch ) ) return;
    int r = i0 / ( N_c + 2 * ch );
    int c = i0 % ( N_c + 2 * ch );
    int i = row_offset * ( r + halo - ch ) + ( halo - ch ) + c;

    const C2f wf = in[i];
    const C2f wf_mi = { wf.im, -wf.re };
    const float norm = wf.re * wf.re + wf.im * wf.im;

    // hamiltonian = ((m2*wf + vert*one_over_dy2) + horiz*one_over_dx2) * m_eff_scaled
    C2f h;
    h.re = m2_over_dx2_p_dy2 * wf.re;
    h.im = m2_over_dx2_p_dy2 * wf.im;
    h.re += ( in[i + row_offset].re + in[i - row_offset].re ) * one_over_dy2;
    h.im += ( in[i + row_offset].im + in[i - row_offset].im ) * one_over_dy2;
    h.re += ( in[i + 1].re + in[i - 1].re ) * one_over_dx2;
    h.im += ( in[i + 1].im + in[i - 1].im ) * one_over_dx2;
    h.re *= m_eff_scaled;
    h.im *= m_eff_scaled;

    C2f wf_plus = { h.im, -h.re }; // mi_conjugate
    wf_plus.re *= one_over_h_bar_s;
    wf_plus.im *= one_over_h_bar_s;
    const float nl = one_over_h_bar_s * g_c * norm;
    wf_plus.re += wf_mi.re * nl;
    wf_plus.im += wf_mi.im * nl;
    const float damp = 0.5f * gamma_c;
    wf_plus.re -= wf.re * damp;
    wf_plus.im -= wf.im * damp;
    out[i] = wf_plus;
}
)CUF";

/**
 * @brief Compares the emitted gp_scalar kernel with the AOT reference at every stage halo.
 * Both sides go through NVRTC, which isolates the DSL body and skeleton addressing
 * from codegen; the interior is compared at rows/cols halo..halo+n-1, because a
 * fixed offset of 1 would read poisoned halo memory at ch < halo.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] n [int] Interior edge length in cells.
 * @param[in] halo [int] Halo width in cells; every stage halo up to it is checked.
 */
void roundTripGpScalarCh( const Device& dev, int n, int halo ) {
    std::printf( "-- device: gp_scalar vs AOT-exact reference per stage --\n" );
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;

    const std::string src_text = readFile( PHOENIX_FIXTURES_DIR "/gp_scalar.dsl" );
    const float kParams[7] = { 1.0f, -0.5f, 1.0f, 1.0f, 1.0f, 3e-06f, 0.15f };
    std::srand( 777 );
    std::vector<C2> host_in( padded );
    for ( C2& c : host_in ) {
        c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }

    for ( int ch = halo; ch >= 0; --ch ) {
        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "gp_scalar_ch" + std::to_string( ch );
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { n, n, halo, ch, row_offset };
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src_text, cfg.kernel_name, cfg );
        CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

        PHOENIX::DSL::DslKernel ref_meta;
        ref_meta.entry_name = "ref_scalar";
        ref_meta.source = kRefScalarCu;
        CompiledKernel ref = compileKernel( dev, ref_meta, "ref_scalar_ch" + std::to_string( ch ), true );

        void* in_dev = nullptr;
        void* out_dsl = nullptr;
        void* out_ref = nullptr;
        cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
        cudaCheck( cudaMalloc( &out_dsl, padded * sizeof( C2 ) ), "malloc out dsl" );
        cudaCheck( cudaMalloc( &out_ref, padded * sizeof( C2 ) ), "malloc out ref" );
        cudaCheck( cudaMemset( out_dsl, 0x5A, padded * sizeof( C2 ) ), "poison out dsl" );
        cudaCheck( cudaMemset( out_ref, 0x3C, padded * sizeof( C2 ) ), "poison out ref" );
        cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        std::vector<std::uint8_t> bytes( sizeof( float ) * 7 );
        std::memcpy( bytes.data(), kParams, sizeof( float ) * 7 );
        args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( k, { { "in_wf", in_dev }, { "out_wf", out_dsl } }, padded, args, owned );
        const int grid = ( ( n + 2 * ch ) * ( n + 2 * ch ) + 255 ) / 256;
        launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );

        std::vector<void*> ref_ptrs;
        int i_dummy = 0;
        int geom[5] = { n, n, halo, ch, row_offset };
        float phys[7];
        std::memcpy( phys, kParams, sizeof( phys ) );
        SlangBuffer sbin{ in_dev, padded }, sbout{ out_ref, padded };
        ref_ptrs = { &i_dummy, &geom[0], &geom[1], &geom[2], &geom[3], &geom[4], &sbin, &sbout,
                     &phys[0], &phys[1], &phys[2], &phys[3], &phys[4], &phys[5], &phys[6] };
        launch( ref.module, "ref_scalar", grid, ref_ptrs.data() );

        cudaCheck( cudaDeviceSynchronize(), "sync per-ch" );
        std::vector<C2> hd( padded ), hr( padded );
        cudaCheck( cudaMemcpy( hd.data(), out_dsl, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull dsl" );
        cudaCheck( cudaMemcpy( hr.data(), out_ref, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull ref" );

        double max_rel = 0.0;
        for ( int r = 0; r < n; ++r )
            for ( int c = 0; c < n; ++c ) {
                const size_t idx = size_t( row_offset ) * ( r + halo ) + halo + c;
                const double den = std::max( { std::abs( (double)hr[idx].re ), std::abs( (double)hr[idx].im ), 1e-30 } );
                const double rel = std::max( std::abs( (double)hd[idx].re - (double)hr[idx].re ) / den,
                                             std::abs( (double)hd[idx].im - (double)hr[idx].im ) / den );
                max_rel = std::max( max_rel, rel );
            }
        std::printf( "  ch=%d : maxRel %.3e\n", ch, max_rel );
        CHECK( max_rel <= kAotUlpTol, ( "gp_scalar matches AOT reference within tolerance at ch=" + std::to_string( ch ) ).c_str() );

        cudaFree( in_dev );
        cudaFree( out_dsl );
        cudaFree( out_ref );
    }
}

/**
 * @brief Hand-written CUDA reference for the AOT summation kernel.
 */
static const char* kRefSumCu = R"CUF(
struct C2f { float re; float im; };
extern "C" __global__ void ref_sum( int /*i*/, int N_c, int N_r, int halo, int ch, int row_offset,
    const C2f* __restrict__ in, const C2f* __restrict__ k, C2f* __restrict__ out,
    float dt, float w0, float w1, float w2, float w3 ) {
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i0 >= ( N_c + 2 * ch ) * ( N_r + 2 * ch ) ) return;
    int r = i0 / ( N_c + 2 * ch );
    int c = i0 % ( N_c + 2 * ch );
    int i = row_offset * ( r + halo - ch ) + ( halo - ch ) + c;
    int stride = row_offset * ( N_r + 2 * halo );
    C2f res = { w3 * k[i + 3 * stride].re, w3 * k[i + 3 * stride].im };
    res = { w2 * k[i + 2 * stride].re + res.re, w2 * k[i + 2 * stride].im + res.im };
    res = { w1 * k[i + 1 * stride].re + res.re, w1 * k[i + 1 * stride].im + res.im };
    res = { w0 * k[i + 0 * stride].re + res.re, w0 * k[i + 0 * stride].im + res.im };
    out[i] = { in[i].re + dt * res.re, in[i].im + dt * res.im };
}
)CUF";

/**
 * @brief Compares the emitted summation kernel with the AOT reference at every stage.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] n [int] Interior edge length in cells.
 * @param[in] halo [int] Halo width in cells; every stage halo up to it is checked.
 */
void roundTripSummationAot( const Device& dev, int n, int halo ) {
    std::printf( "-- device: summation vs AOT-exact reference per stage --\n" );
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const double weights[4] = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    const float dt = 0.001f;
    const float kWeights[4] = { float( 1.0 / 6.0 ), float( 1.0 / 3.0 ), float( 1.0 / 3.0 ), float( 1.0 / 6.0 ) };

    for ( int ch = halo; ch >= 0; --ch ) {
        PHOENIX::DSL::SummationOptions opts;
        opts.weights.assign( weights, weights + 4 );
        opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
        const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "sum_ch" + std::to_string( ch );
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.geometry = { n, n, halo, ch, row_offset };
        cfg.bake_set = spec.baked_weights;
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
        CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

        PHOENIX::DSL::DslKernel ref_meta;
        ref_meta.entry_name = "ref_sum";
        ref_meta.source = kRefSumCu;
        CompiledKernel ref = compileKernel( dev, ref_meta, "ref_sum_ch" + std::to_string( ch ), true );

        std::srand( 4242 + ch );
        std::vector<C2> hk( 4 * padded ), hin( padded );
        for ( C2& c : hk ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }
        for ( C2& c : hin ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }

        void* k_dev = nullptr; void* in_dev = nullptr; void* out_dsl = nullptr; void* out_ref = nullptr;
        cudaCheck( cudaMalloc( &k_dev, 4 * padded * sizeof( C2 ) ), "malloc k" );
        cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
        cudaCheck( cudaMalloc( &out_dsl, padded * sizeof( C2 ) ), "malloc out dsl" );
        cudaCheck( cudaMalloc( &out_ref, padded * sizeof( C2 ) ), "malloc out ref" );
        cudaCheck( cudaMemset( out_dsl, 0x5A, padded * sizeof( C2 ) ), "poison out dsl" );
        cudaCheck( cudaMemset( out_ref, 0x3C, padded * sizeof( C2 ) ), "poison out ref" );
        cudaCheck( cudaMemcpy( k_dev, hk.data(), 4 * padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy k" );
        cudaCheck( cudaMemcpy( in_dev, hin.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        std::vector<std::uint8_t> bytes( sizeof( float ) );
        std::memcpy( bytes.data(), &dt, sizeof( float ) );
        args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dsl } }, padded, args, owned );
        const int grid = ( ( n + 2 * ch ) * ( n + 2 * ch ) + 255 ) / 256;
        launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );

        std::vector<void*> ref_ptrs;
        int i_dummy = 0;
        int geom[5] = { n, n, halo, ch, row_offset };
        float dtf = dt, wf[4];
        std::memcpy( wf, kWeights, sizeof( wf ) );
        SlangBuffer sbin{ in_dev, padded }, sbk{ k_dev, 4 * padded }, sbout{ out_ref, padded };
        ref_ptrs = { &i_dummy, &geom[0], &geom[1], &geom[2], &geom[3], &geom[4], &sbin, &sbk, &sbout,
                     &dtf, &wf[0], &wf[1], &wf[2], &wf[3] };
        launch( ref.module, "ref_sum", grid, ref_ptrs.data() );

        cudaCheck( cudaDeviceSynchronize(), "sync sum per-ch" );
        std::vector<C2> hd( padded ), hr( padded );
        cudaCheck( cudaMemcpy( hd.data(), out_dsl, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull dsl" );
        cudaCheck( cudaMemcpy( hr.data(), out_ref, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull ref" );

        double max_rel = 0.0;
        for ( int r = 0; r < n; ++r )
            for ( int c = 0; c < n; ++c ) {
                const size_t idx = size_t( row_offset ) * ( r + halo ) + halo + c;
                const double den = std::max( { std::abs( (double)hr[idx].re ), std::abs( (double)hr[idx].im ), 1e-30 } );
                const double rel = std::max( std::abs( (double)hd[idx].re - (double)hr[idx].re ) / den,
                                             std::abs( (double)hd[idx].im - (double)hr[idx].im ) / den );
                max_rel = std::max( max_rel, rel );
            }
        std::printf( "  sum ch=%d : maxRel %.3e\n", ch, max_rel );
        CHECK( max_rel <= kAotUlpTol, ( "summation matches AOT reference within tolerance at ch=" + std::to_string( ch ) ).c_str() );

        cudaFree( k_dev ); cudaFree( in_dev ); cudaFree( out_dsl ); cudaFree( out_ref );
    }
}

/**
 * @brief Verifies that summation weights map positionally onto K stages.
 * A caller wanting a later stage pads with leading zeros: weights {0, 0.5} must
 * read stage 1 and never stage 0.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] n [int] Interior edge length in cells.
 */
void roundTripSummationStageOffset( const Device& dev, int n ) {
    std::printf( "-- device: summation stage selection via leading zeros --\n" );
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const double weights[2] = { 0.0, 0.5 };
    const float dt = 0.001f;

    PHOENIX::DSL::SummationOptions opts;
    opts.weights.assign( weights, weights + 2 );
    opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
    const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

    CHECK( spec.source.body.find( "0 * stage_stride" ) == std::string::npos,
           "zero weight is skipped: stage 0 is not loaded" );
    CHECK( spec.source.body.find( "1 * stage_stride" ) != std::string::npos,
           "non-zero weight 1 loads stage 1" );

    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "sum_stage_offset";
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.geometry = { n, n, halo, 0, row_offset };
    cfg.bake_set = spec.baked_weights;
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
    CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

    std::srand( 9001 );
    std::vector<C2> hk( 2 * padded ), hin( padded );
    for ( size_t j = 0; j < padded; ++j ) hk[j] = C2{ 1e6f, -1e6f };
    for ( size_t j = padded; j < hk.size(); ++j ) {
        hk[j].re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        hk[j].im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
    for ( C2& c : hin ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }

    void* k_dev = nullptr; void* in_dev = nullptr; void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &k_dev, 2 * padded * sizeof( C2 ) ), "malloc k" );
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( C2 ) ), "malloc out" );
    cudaCheck( cudaMemset( out_dev, 0x5A, padded * sizeof( C2 ) ), "poison out" );
    cudaCheck( cudaMemcpy( k_dev, hk.data(), 2 * padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy k" );
    cudaCheck( cudaMemcpy( in_dev, hin.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    std::vector<std::uint8_t> bytes( sizeof( float ) );
    std::memcpy( bytes.data(), &dt, sizeof( float ) );
    args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

    OwnedArgVectors owned;
    auto plan = makeLaunchPlan( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dev } }, padded, args, owned );
    launch( ck.module, ck.entry.c_str(), ( n * n + 255 ) / 256, plan.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync stage offset" );

    std::vector<C2> hd( padded );
    cudaCheck( cudaMemcpy( hd.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull out" );

    double max_rel = 0.0;
    for ( int r = 0; r < n; ++r )
        for ( int c = 0; c < n; ++c ) {
            const size_t idx = size_t( row_offset ) * ( r + halo ) + halo + c;
            const double want_re = (double)hin[idx].re + (double)dt * 0.5 * (double)hk[padded + idx].re;
            const double want_im = (double)hin[idx].im + (double)dt * 0.5 * (double)hk[padded + idx].im;
            const double den = std::max( { std::abs( want_re ), std::abs( want_im ), 1e-30 } );
            max_rel = std::max( max_rel, std::max( std::abs( (double)hd[idx].re - want_re ) / den,
                                                   std::abs( (double)hd[idx].im - want_im ) / den ) );
        }
    std::printf( "  stage-offset maxRel %.3e\n", max_rel );
    CHECK( max_rel <= kAotUlpTol, "weights {0, 0.5} sum K stage 1, not stage 0" );

    cudaFree( k_dev ); cudaFree( in_dev ); cudaFree( out_dev );
}

/**
 * @brief Round-trips the RK4 summation kernel in fp32, fp64, complex-dt and error modes.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] n [int] Interior edge length in cells.
 */
void roundTripSummation( const Device& dev, int n ) {
    std::printf( "-- device: summation round-trip (RK4 tableau, N=%d) --\n", n );
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const int grid = ( n * n + 255 ) / 256;

    const double weights[4] = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };

    struct Case {
        const char* tag;
        PHOENIX::DSL::PrecisionCeiling ceiling;
        bool complex_dt;
        double tol;
        PHOENIX::DSL::SummationMode mode;
    };
    const Case cases[] = {
        { "sum_fp32", PHOENIX::DSL::PrecisionCeiling::FP32, false, 1e-5, PHOENIX::DSL::SummationMode::SumToInput },
        { "sum_fp64", PHOENIX::DSL::PrecisionCeiling::FP64, false, 1e-13, PHOENIX::DSL::SummationMode::SumToInput },
        { "sum_cdt", PHOENIX::DSL::PrecisionCeiling::FP32, true, 1e-5, PHOENIX::DSL::SummationMode::SumToInput },
        { "err_fp32", PHOENIX::DSL::PrecisionCeiling::FP32, false, 1e-4, PHOENIX::DSL::SummationMode::Error },
    };

    for ( const auto& tc : cases ) {
        const bool is_error = tc.mode == PHOENIX::DSL::SummationMode::Error;
        PHOENIX::DSL::SummationOptions opts;
        opts.weights.assign( weights, weights + 4 );
        opts.mode = tc.mode;
        opts.complex_dt = tc.complex_dt;
        opts.buffer_types = { PHOENIX::DSL::VectorType::Complex32, PHOENIX::DSL::VectorType::Complex64 };
        const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

        PHOENIX::DSL::EmitConfig cfg;
        cfg.kernel_name = "sum_to_input";
        cfg.ceiling = tc.ceiling;
        cfg.geometry = { n, n, halo, 0, row_offset };
        cfg.bake_set = spec.baked_weights;
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
        CompiledKernel ck = compileKernel( dev, k, tc.tag  );

        const bool is64 = tc.ceiling == PHOENIX::DSL::PrecisionCeiling::FP64;
        const size_t elem = is64 ? sizeof( D2 ) : sizeof( C2 );
        const size_t real_elem = is64 ? sizeof( double ) : sizeof( float );
        const double dt = 0.001;

        std::vector<double> hk_re( 4 * padded ), hk_im( 4 * padded ), hin_re( padded ), hin_im( padded );
        std::srand( 4321 );
        for ( size_t s = 0; s < 4; ++s )
            for ( size_t i = 0; i < padded; ++i ) {
                hk_re[s * padded + i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
                hk_im[s * padded + i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
            }
        for ( size_t i = 0; i < padded; ++i ) {
            hin_re[i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
            hin_im[i] = double( std::rand() % 10001 ) / 5000.0 - 1.0;
        }

        auto pack = [&]( std::vector<std::uint8_t>& bytes, double re, double im ) {
            if ( is64 ) {
                D2 d{ re, im };
                bytes.insert( bytes.end(), reinterpret_cast<std::uint8_t*>( &d ), reinterpret_cast<std::uint8_t*>( &d ) + sizeof( D2 ) );
            } else {
                C2 c{ float( re ), float( im ) };
                bytes.insert( bytes.end(), reinterpret_cast<std::uint8_t*>( &c ), reinterpret_cast<std::uint8_t*>( &c ) + sizeof( C2 ) );
            }
        };
        std::vector<std::uint8_t> hk_bytes, hin_bytes;
        for ( size_t s = 0; s < 4; ++s )
            for ( size_t i = 0; i < padded; ++i ) pack( hk_bytes, hk_re[s * padded + i], hk_im[s * padded + i] );
        for ( size_t i = 0; i < padded; ++i ) pack( hin_bytes, hin_re[i], hin_im[i] );

        void* k_dev = nullptr;
        void* in_dev = nullptr;
        void* out_dev = nullptr;
        cudaCheck( cudaMalloc( &k_dev, 4 * padded * elem ), "malloc k" );
        cudaCheck( cudaMemcpy( k_dev, hk_bytes.data(), hk_bytes.size(), cudaMemcpyHostToDevice ), "copy k" );
        std::map<std::string, void*> matrix_ptrs = { { "k", k_dev } };
        if ( is_error ) {
            cudaCheck( cudaMalloc( &out_dev, padded * real_elem ), "malloc err" );
            matrix_ptrs.emplace( "rk_error", out_dev );
        } else {
            cudaCheck( cudaMalloc( &in_dev, padded * elem ), "malloc in" );
            cudaCheck( cudaMalloc( &out_dev, padded * elem ), "malloc out" );
            cudaCheck( cudaMemcpy( in_dev, hin_bytes.data(), hin_bytes.size(), cudaMemcpyHostToDevice ), "copy in" );
            matrix_ptrs.emplace( "in", in_dev );
            matrix_ptrs.emplace( "out", out_dev );
        }

        std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
        {
            std::vector<std::uint8_t> bytes( is64 ? 8 : 4 );
            if ( is64 ) std::memcpy( bytes.data(), &dt, 8 );
            else { const float dtf = float( dt ); std::memcpy( bytes.data(), &dtf, 4 ); }
            args[is64 ? PHOENIX::DSL::VectorType::Float64 : PHOENIX::DSL::VectorType::Float32] = std::move( bytes );
        }
        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( k, matrix_ptrs, padded, args, owned );
        launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
        cudaCheck( cudaDeviceSynchronize(), "sync summation" );

        std::vector<std::uint8_t> hout( is_error ? padded * real_elem : padded * elem );
        cudaCheck( cudaMemcpy( hout.data(), out_dev, hout.size(), cudaMemcpyDeviceToHost ), "pull out" );

        double max_rel = 0.0;
        for ( int r = 0; r < n; ++r )
            for ( int c = 0; c < n; ++c ) {
                const size_t idx = size_t( row_offset ) * ( r + 1 ) + 1 + c;
                double res_re = 0.0, res_im = 0.0;
                for ( int s = 0; s < 4; ++s ) {
                    res_re += weights[s] * hk_re[size_t( s ) * padded + idx];
                    res_im += weights[s] * hk_im[size_t( s ) * padded + idx];
                }
                double ref = 0.0;
                if ( is_error ) {
                    ref = dt * dt * ( res_re * res_re + res_im * res_im );
                } else {
                    double ore = hin_re[idx], oim = hin_im[idx];
                    if ( tc.complex_dt ) {
                        ore += dt * res_im;
                        oim -= dt * res_re;
                    } else {
                        ore += dt * res_re;
                        oim += dt * res_im;
                    }
                    double dre = 0.0, dim = 0.0;
                    const std::uint8_t* p = hout.data() + idx * elem;
                    if ( is64 ) {
                        D2 d; std::memcpy( &d, p, sizeof( D2 ) );
                        dre = d.re; dim = d.im;
                    } else {
                        C2 c2; std::memcpy( &c2, p, sizeof( C2 ) );
                        dre = c2.re; dim = c2.im;
                    }
                    const double den = std::max( { std::abs( ore ), std::abs( oim ), 1e-30 } );
                    max_rel = std::max( { max_rel, std::abs( dre - ore ) / den, std::abs( dim - oim ) / den } );
                    continue;
                }
                double got = 0.0;
                const std::uint8_t* p = hout.data() + idx * real_elem;
                if ( is64 ) std::memcpy( &got, p, sizeof( double ) );
                else { float f; std::memcpy( &f, p, sizeof( float ) ); got = f; }
                const double den = std::max( std::abs( ref ), 1e-30 );
                max_rel = std::max( max_rel, std::abs( got - ref ) / den );
            }

        std::printf( "  %-10s vs host reference: maxRel %.3e (tol %.1e)\n", tc.tag, max_rel, tc.tol );
        CHECK( max_rel < tc.tol, tc.tag );

        cudaFree( k_dev );
        cudaFree( in_dev );
        cudaFree( out_dev );
    }
}

/**
 * @brief Runs the multi-element summation kernel and checks every domain element.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 * @param[in] n [int] Interior edge length in cells.
 */
void roundTripSummationVectorized( const Device& dev, int n ) {
    std::printf( "-- device: vectorized summation (EPT=%d) --\n", PHOENIX::DSL::kSummationElementsPerThread );
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const double weights[4] = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    const float dt = 0.001f;

    PHOENIX::DSL::SummationOptions opts;
    opts.weights.assign( weights, weights + 4 );
    opts.mode = PHOENIX::DSL::SummationMode::SumToInput;
    opts.elements_per_thread = PHOENIX::DSL::kSummationElementsPerThread;
    const PHOENIX::DSL::SummationSpec spec = PHOENIX::DSL::emitSummationSource( opts );

    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "sum_vec";
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.geometry = { n, n, halo, 0, row_offset };
    cfg.bake_set = spec.baked_weights;
    cfg.elements_per_thread = opts.elements_per_thread;
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( spec.source, cfg );
    CHECK( k.source.find( "PHOENIX_EPT" ) != std::string::npos, "vectorized summation bakes EPT" );
    CompiledKernel ck = compileKernel( dev, k, cfg.kernel_name );

    std::srand( 5150 );
    std::vector<C2> hk( 4 * padded ), hin( padded );
    for ( C2& c : hk ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }
    for ( C2& c : hin ) { c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f; c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f; }

    void* k_dev = nullptr; void* in_dev = nullptr; void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &k_dev, 4 * padded * sizeof( C2 ) ), "malloc k" );
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( C2 ) ), "malloc out" );
    cudaCheck( cudaMemset( out_dev, 0x5A, padded * sizeof( C2 ) ), "poison out" );
    cudaCheck( cudaMemcpy( k_dev, hk.data(), 4 * padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy k" );
    cudaCheck( cudaMemcpy( in_dev, hin.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    std::vector<std::uint8_t> bytes( sizeof( float ) );
    std::memcpy( bytes.data(), &dt, sizeof( float ) );
    args[PHOENIX::DSL::VectorType::Float32] = std::move( bytes );

    OwnedArgVectors owned;
    auto plan = makeLaunchPlan( k, { { "k", k_dev }, { "in", in_dev }, { "out", out_dev } }, padded, args, owned );
    const int domain = n * n;
    const int ept = PHOENIX::DSL::kSummationElementsPerThread;
    const int threads = ( domain + ept - 1 ) / ept;
    const int grid = ( threads + 255 ) / 256;
    launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync vectorized sum" );

    std::vector<C2> hd( padded );
    cudaCheck( cudaMemcpy( hd.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull out" );

    double max_rel = 0.0;
    for ( int r = 0; r < n; ++r )
        for ( int c = 0; c < n; ++c ) {
            const size_t idx = size_t( row_offset ) * ( r + 1 ) + 1 + c;
            double rr = 0.0, ri = 0.0;
            for ( int s = 0; s < 4; ++s ) {
                rr += weights[s] * hk[size_t( s ) * padded + idx].re;
                ri += weights[s] * hk[size_t( s ) * padded + idx].im;
            }
            const double ore = (double)hin[idx].re + (double)dt * rr;
            const double oim = (double)hin[idx].im + (double)dt * ri;
            const double den = std::max( { std::abs( ore ), std::abs( oim ), 1e-30 } );
            max_rel = std::max( { max_rel, std::abs( (double)hd[idx].re - ore ) / den,
                                  std::abs( (double)hd[idx].im - oim ) / den } );
        }
    std::printf( "  vectorized sum maxRel %.3e\n", max_rel );
    CHECK( max_rel < 1e-5, "vectorized summation matches host reference (every element visited once)" );

    cudaFree( k_dev ); cudaFree( in_dev ); cudaFree( out_dev );
}

/**
 * @brief Launches a kernel taking int64 and float16 scalar arguments.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 */
void roundTripDatatypeSmoke( const Device& dev ) {
    std::printf( "-- device: datatype smoke (int64 + float16 scalars) --\n" );
    const int n = 8;
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const int grid = ( n * n + 255 ) / 256;

    const std::string dsl = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/datatype_smoke.dsl" );
    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "datatype_smoke";
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.geometry = { n, n, halo, 0, row_offset };
    const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( dsl, "datatype_smoke", cfg );
    CompiledKernel ck = compileKernel( dev, k, "datatype_smoke"  );

    void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( float ) ), "malloc out" );

    std::map<PHOENIX::DSL::VectorType, std::vector<std::uint8_t>> args;
    {
        const int64_t a = 7;
        std::vector<std::uint8_t> b64( sizeof( a ) );
        std::memcpy( b64.data(), &a, sizeof( a ) );
        args[PHOENIX::DSL::VectorType::Int64] = std::move( b64 );

        const std::uint16_t half_15 = 0x3E00; ///< half-precision 1.5
        std::vector<std::uint8_t> bh( sizeof( half_15 ) );
        std::memcpy( bh.data(), &half_15, sizeof( half_15 ) );
        args[PHOENIX::DSL::VectorType::Float16] = std::move( bh );
    }
    OwnedArgVectors owned;
    auto plan = makeLaunchPlan( k, { { "out", out_dev } }, padded, args, owned );
    launch( ck.module, ck.entry.c_str(), grid, plan.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync smoke" );

    std::vector<float> hout( padded );
    cudaCheck( cudaMemcpy( hout.data(), out_dev, padded * sizeof( float ), cudaMemcpyDeviceToHost ), "pull out" );
    bool ok = true;
    for ( int r = 0; r < n && ok; ++r )
        for ( int c = 0; c < n && ok; ++c ) {
            const size_t idx = size_t( row_offset ) * ( r + 1 ) + 1 + c;
            if ( hout[idx] != 8.5f ) ok = false;
        }
    CHECK( ok, "int64+float16 arguments produce expected output" );

    cudaFree( out_dev );
}

/**
 * @brief cudaMalloc-backed Buffer for the DeviceArguments device round-trip.
 * @note The test cannot link the main binary's BufferCUDA, so this reimplements the
 * slice of it the round-trip needs.
 */
class CudaTestBuffer : public PHOENIX::Buffer {
   public:
    CudaTestBuffer( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name )
        : bytes_( bytes ), flags_( flags ), name_( name ) {}

    ~CudaTestBuffer() override {
        freeDevice();
        freeHost();
    }

    void* devicePtr() override {
        if ( !dev_ && bytes_ ) cudaCheck( cudaMalloc( &dev_, bytes_ ), "cudaMalloc (DeviceArguments buffer)" );
        return dev_;
    }
    void* hostPtr() override {
        if ( !host_ && bytes_ ) host_ = std::malloc( bytes_ );
        return host_;
    }
    void get() override {
        if ( !bytes_ || !dev_ || !host_ ) return;
        cudaCheck( cudaMemcpy( host_, dev_, bytes_, cudaMemcpyDeviceToHost ), "cudaMemcpy D2H (DeviceArguments buffer)" );
    }
    void set() override {
        if ( !bytes_ || !host_ ) return;
        cudaCheck( cudaMemcpy( devicePtr(), host_, bytes_, cudaMemcpyHostToDevice ), "cudaMemcpy H2D (DeviceArguments buffer)" );
    }
    PHOENIX::DeviceAddress deviceAddress() override { return reinterpret_cast<PHOENIX::DeviceAddress>( devicePtr() ); }
    void copyIn( size_t offset, size_t bytes, const void* src ) override {
        if ( !bytes ) return;
        cudaCheck( cudaMemcpy( static_cast<unsigned char*>( devicePtr() ) + offset, src, bytes, cudaMemcpyHostToDevice ),
                   "cudaMemcpy H2D (Buffer::copyIn)" );
    }
    void copyOut( size_t offset, size_t bytes, void* dst ) override {
        if ( !bytes || !dev_ ) return;
        cudaCheck( cudaMemcpy( dst, static_cast<const unsigned char*>( dev_ ) + offset, bytes, cudaMemcpyDeviceToHost ),
                   "cudaMemcpy D2H (Buffer::copyOut)" );
    }
    void zeroDevice() override {
        if ( !bytes_ || !dev_ ) return;
        cudaCheck( cudaMemset( dev_, 0, bytes_ ), "cudaMemset (Buffer::zeroDevice)" );
    }
    bool persistentHost() const override { return flags_ == PHOENIX::BufferPersistence::PersistentHost || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    bool persistentDevice() const override { return flags_ == PHOENIX::BufferPersistence::PersistentDevice || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    size_t sizeBytes() const override { return bytes_; }
    void freeDevice() override {
        if ( dev_ ) {
            cudaFree( dev_ );
            dev_ = nullptr;
        }
    }
    void freeHost() override {
        std::free( host_ );
        host_ = nullptr;
    }

   private:
    size_t bytes_;
    PHOENIX::BufferPersistence flags_;
    std::string name_;
    void* dev_ = nullptr;
    void* host_ = nullptr;
};

/**
 * @brief True when @p out equals @p in with @p re_shift added to the real part.
 * @param[in] out [const std::vector<C2>&] Kernel output.
 * @param[in] in [const std::vector<C2>&] Kernel input.
 * @param[in] n [int] Interior edge length in cells.
 * @param[in] row_offset [int] Padded row stride in elements.
 * @param[in] re_shift [float] Value expected to be added to the real part.
  * @return [bool] True when every interior cell matches the shifted input.
 */
static bool matchesShifted( const std::vector<C2>& out, const std::vector<C2>& in,
                            int n, int row_offset, float re_shift ) {
    for ( int r = 1; r <= n; ++r )
        for ( int c = 1; c <= n; ++c ) {
            const size_t i = size_t( row_offset ) * r + c;
            if ( out[i].re != in[i].re + re_shift || out[i].im != in[i].im ) return false;
        }
    return true;
}

/**
 * @brief Drives a DSL kernel from DeviceArguments, including a live parameter update.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 */
void roundTripDeviceArguments( const Device& dev ) {
    std::printf( "-- device: DeviceArguments -> DSL kernel round-trip --\n" );
    const int n = 64;
    const int halo = 1;
    const int row_offset = n + 2 * halo;
    const size_t padded = size_t( row_offset ) * row_offset;
    const int grid = ( n * n + 255 ) / 256;

    const std::string dsl = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/arguments.dsl" );
    CHECK( !dsl.empty(), "arguments.dsl readable" );

    const auto cudaFactory = []( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name ) {
        return std::make_unique<CudaTestBuffer>( bytes, flags, name );
    };

    PHOENIX::DeviceArguments params_fp32( cudaFactory );
    params_fp32.createParameter( "a", PHOENIX::DSL::VectorType::Float32, 1.0 );
    params_fp32.createParameter( "b", PHOENIX::DSL::VectorType::Float32, 2.0 );
    params_fp32.createParameter( "scale", PHOENIX::DSL::VectorType::Int32, 3 );
    params_fp32.syncToDevice();

    PHOENIX::DeviceArguments params_fp64( cudaFactory );
    params_fp64.createParameter( "a", PHOENIX::DSL::VectorType::Float64, 1.5 );
    params_fp64.createParameter( "b", PHOENIX::DSL::VectorType::Float32, 2.0 );
    params_fp64.createParameter( "scale", PHOENIX::DSL::VectorType::Int32, 3 );
    params_fp64.syncToDevice();

    PHOENIX::DSL::EmitConfig cfg;
    cfg.kernel_name = "arguments";
    cfg.geometry = { n, n, halo, 0, row_offset };
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    const PHOENIX::DSL::DslKernel k_fp32 = PHOENIX::DSL::emitKernel( dsl, "arguments", cfg );
    int a_idx = -1, b_idx = -1, scale_idx = -1;
    for ( const PHOENIX::DSL::Binding& b : k_fp32.bindings ) {
        if ( b.name == "a" ) a_idx = b.index;
        else if ( b.name == "b" ) b_idx = b.index;
        else if ( b.name == "scale" ) scale_idx = b.index;
    }
    CHECK( a_idx == 0 && b_idx == 1, "a/b on the float32 vector at 0/1" );
    CHECK( scale_idx == 0, "scale on the int32 vector at 0" );
    CHECK( k_fp32.used_vectors.size() == 2, "float32 + int32 vectors used" );
    CompiledKernel ck_fp32 = compileKernel( dev, k_fp32, "arguments_fp32" );

    PHOENIX::DSL::EmitConfig cfg64 = cfg;
    cfg64.ceiling = PHOENIX::DSL::PrecisionCeiling::FP64;
    const PHOENIX::DSL::DslKernel k_fp64 = PHOENIX::DSL::emitKernel( dsl, "arguments", cfg64 );
    CompiledKernel ck_fp64 = compileKernel( dev, k_fp64, "arguments_fp64" );

    void* in_dev = nullptr;
    void* out_dev = nullptr;
    cudaCheck( cudaMalloc( &in_dev, padded * sizeof( C2 ) ), "malloc in" );
    cudaCheck( cudaMalloc( &out_dev, padded * sizeof( C2 ) ), "malloc out" );
    std::vector<C2> host_in( padded ), host_out( padded );
    std::srand( 2026 );
    for ( C2& c : host_in ) {
        c.re = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
        c.im = float( std::rand() % 20001 ) / 20000.0f - 1.0f;
    }
    cudaCheck( cudaMemcpy( in_dev, host_in.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy in" );

    const auto matrix_resolver = [&]( const std::string& name, SlangBuffer& out ) -> bool {
        if ( name != "in_wf" && name != "out_wf" ) return false;
        out = { name == "in_wf" ? in_dev : out_dev, padded };
        return true;
    };
    const auto vector_resolver = []( PHOENIX::DeviceArguments& params ) {
        return [&params]( PHOENIX::DSL::VectorType t, SlangBuffer& out ) -> bool {
            if ( params.count( t ) == 0 ) return false;
            out = { params.devicePtr( t ), params.count( t ) };
            return true;
        };
    };

    auto plan_fp32 = PHOENIX::DSL::KernelArgList::make( k_fp32, matrix_resolver, vector_resolver( params_fp32 ) );
    launch( ck_fp32.module, ck_fp32.entry.c_str(), grid, plan_fp32.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync fp32" );
    cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull fp32" );
    CHECK( matchesShifted( host_out, host_in, n, row_offset, 6.0f ), "fp32 kernel output matches host reference (a+b+scale)" );

    auto plan_fp64 = PHOENIX::DSL::KernelArgList::make( k_fp64, matrix_resolver, vector_resolver( params_fp64 ) );
    launch( ck_fp64.module, ck_fp64.entry.c_str(), grid, plan_fp64.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync fp64" );
    cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull fp64" );
    CHECK( matchesShifted( host_out, host_in, n, row_offset, 6.5f ), "fp64 kernel output matches host reference (float64 param)" );

    params_fp32.setParameter( "b", 2.5 );
    params_fp32.setParameter( "scale", 10 );
    params_fp32.syncToDevice();
    CHECK( params_fp32.getParameter( "b" ) == 2.5 && params_fp32.getParameter( "scale" ) == 10.0, "host mirror updated" );
    float host_f32[2];
    cudaCheck( cudaMemcpy( host_f32, params_fp32.devicePtr( PHOENIX::DSL::VectorType::Float32 ), 2 * sizeof( float ), cudaMemcpyDeviceToHost ), "pull updated float32" );
    std::int32_t host_i32 = 0;
    cudaCheck( cudaMemcpy( &host_i32, params_fp32.devicePtr( PHOENIX::DSL::VectorType::Int32 ), sizeof( std::int32_t ), cudaMemcpyDeviceToHost ), "pull updated int32" );
    CHECK( host_f32[0] == 1.0f && host_f32[1] == 2.5f, "updated float32 bytes on device" );
    CHECK( host_i32 == 10, "updated int32 bytes on device" );
    launch( ck_fp32.module, ck_fp32.entry.c_str(), grid, plan_fp32.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync fp32 update" );
    cudaCheck( cudaMemcpy( host_out.data(), out_dev, padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull fp32 update" );
    CHECK( matchesShifted( host_out, host_in, n, row_offset, 13.5f ), "updated params visible without re-record (live vector-loads)" );

    cudaFree( in_dev );
    cudaFree( out_dev );
}

/**
 * @brief Emits and compiles every utility-kernel family through the real pipeline.
 * Nothing is launched: this is purely the per-family compile gate, checked for both
 * the CUDA and the Vulkan target.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 */

void emitCompileUtilityKernels( const Device& dev ) {
    std::printf( "-- device: utility-kernel emission + compile --\n" );
    const PHOENIX::DSL::PrecisionCeiling fp32 = PHOENIX::DSL::PrecisionCeiling::FP32;

    auto check = [&]( const std::string& name, const PHOENIX::DSL::EmitConfig& cfg ) {
        std::string label = "s16 " + name + " (" + cfg.kernel_name + ")";
        const std::string src = readFile( std::string( PHOENIX_KERNELS_DIR ) + "/" + name + ".dsl" );
        if ( src.empty() ) {
            CHECK( false, ( label + ".dsl readable" ).c_str() );
            return;
        }
        try {
            const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, name, cfg );
            (void)compileKernel( dev, k, "s16_" + name );
            CHECK( true, ( label + " emits + compiles" ).c_str() );
            PHOENIX::DSL::EmitConfig vk = cfg;
            vk.target = PHOENIX::DSL::DslTarget::Vulkan;
            const PHOENIX::DSL::DslKernel kv = PHOENIX::DSL::emitKernel( src, name, vk );
            checkSpirV( dev, kv, label + " [vk]" );
        } catch ( const std::exception& e ) {
            std::string m = label + ": " + e.what();
            CHECK( false, m.c_str() );
        }
    };

    const PHOENIX::DSL::GridGeometry full = { 96, 96, 0, 0, 96 };
    const PHOENIX::DSL::GridGeometry linear = { 4096, 1, 0, 0, 4096 };
    const PHOENIX::DSL::GridGeometry halo_geom = { 4 * 8 * 2 * 2, 1, 0, 0, 4 * 8 * 2 * 2,
                                                   48, 48, 2, 2, 2 };
    const PHOENIX::DSL::GridGeometry scatter_geom = { 96, 96, 0, 0, 96, 48, 48, 2, 2, 2 };

    check( "fft_mask", { .kernel_name = "fft_mask", .ceiling = fp32, .geometry = full } );
    check( "fft_shift", { .kernel_name = "fft_shift", .ceiling = fp32, .geometry = full } );

    const std::map<std::string, std::string> halo_c = { { "$T", "complex64 | complex32" } };
    const std::map<std::string, std::string> halo_r = { { "$T", "float64 | float32 | float16" } };

    check( "halo_sync",
           { .kernel_name = "halo_sync_complex", .ceiling = fp32, .geometry = halo_geom,
             .flag_defines = { { "PHOENIX_PERIODIC_X", "0" }, { "PHOENIX_PERIODIC_Y", "0" } },
             .type_aliases = halo_c } );
    check( "halo_sync",
           { .kernel_name = "halo_sync_real", .ceiling = fp32, .geometry = halo_geom,
             .flag_defines = { { "PHOENIX_PERIODIC_X", "1" }, { "PHOENIX_PERIODIC_Y", "1" } },
             .type_aliases = halo_r } );

    check( "halo_to_subgrid", { .kernel_name = "halo_to_subgrid_complex", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_c } );
    check( "halo_to_subgrid", { .kernel_name = "halo_to_subgrid_real", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_r } );
    check( "halo_to_full", { .kernel_name = "halo_to_full_complex", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_c } );
    check( "halo_to_full", { .kernel_name = "halo_to_full_real", .ceiling = fp32, .geometry = scatter_geom, .type_aliases = halo_r } );
    check( "halo_to_subgrid",
           { .kernel_name = "halo_to_subgrid_complex_h0", .ceiling = fp32, .geometry = { 96, 96, 0, 0, 96, 96, 96, 1, 1, 0 }, .type_aliases = halo_c } );
    check( "halo_to_full",
           { .kernel_name = "halo_to_full_complex_h0", .ceiling = fp32, .geometry = { 96, 96, 0, 0, 96, 96, 96, 1, 1, 0 }, .type_aliases = halo_c } );

    PHOENIX::DSL::EmitConfig reduce = { .kernel_name = "reduce_blocks_real", .ceiling = fp32, .geometry = linear, .block_size = 256, .kind = PHOENIX::DSL::SkeletonKind::Linear };
    check( "reduce_blocks_real", reduce );
    reduce.flag_defines = { { "PHOENIX_REDUCE_ABS2", "1" } };
    check( "reduce_blocks_real", reduce );
    reduce.flag_defines = { { "PHOENIX_REDUCE_ABS", "1" } };
    check( "reduce_blocks_real", reduce );
    reduce.flag_defines = { { "PHOENIX_REDUCE_ABS2", "1" } };
    check( "reduce_blocks_sum_complex", reduce );
    check( "reduce_blocks_abs2_complex", reduce );
    check( "reduce_blocks_abs_complex", reduce );
    PHOENIX::DSL::EmitConfig finish = { .kernel_name = "reduce_finish_real", .ceiling = fp32, .geometry = linear, .block_size = 256, .kind = PHOENIX::DSL::SkeletonKind::Linear };
    check( "reduce_finish_real", finish );
    check( "reduce_finish_complex", finish );
    PHOENIX::DSL::EmitConfig extrema_blocks = finish;
    extrema_blocks.kernel_name = "reduce_extrema_blocks_real";
    extrema_blocks.type_aliases = { { "$T", "float64 | float32 | float16" },
                                    { "$P", "float64 | float32 | float16" } };
    check( "reduce_extrema_blocks", extrema_blocks );
    extrema_blocks.kernel_name = "reduce_extrema_blocks_complex";
    extrema_blocks.type_aliases = { { "$T", "complex64 | complex32" },
                                    { "$P", "float64 | float32" } };
    check( "reduce_extrema_blocks", extrema_blocks );
    for ( int m = 1; m <= 3; ++m ) {
        auto ec = extrema_blocks;
        ec.kernel_name = "reduce_extrema_blocks_complex_map" + std::to_string( m );
        ec.flag_defines = { { "PHOENIX_REDUCE_MAP", std::to_string( m ) } };
        check( "reduce_extrema_blocks", ec );
    }
    {
        auto er = extrema_blocks;
        er.kernel_name = "reduce_extrema_blocks_real_map1";
        er.type_aliases = { { "$T", "float64 | float32 | float16" },
                            { "$P", "float64 | float32 | float16" } };
        er.flag_defines = { { "PHOENIX_REDUCE_MAP", "1" } };
        check( "reduce_extrema_blocks", er );
    }
    PHOENIX::DSL::EmitConfig extrema_finish = finish;
    extrema_finish.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    check( "reduce_extrema_finish", extrema_finish );

    PHOENIX::DSL::EmitConfig stats_blocks = finish;
    stats_blocks.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" } };
    stats_blocks.kernel_name = "reduce_stats_blocks_complex";
    stats_blocks.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
    check( "reduce_stats_blocks", stats_blocks );
    stats_blocks.kernel_name = "reduce_stats_blocks_real";
    stats_blocks.type_aliases = { { "$T", "float64 | float32 | float16" }, { "$P", "float64 | float32 | float16" } };
    check( "reduce_stats_blocks", stats_blocks );
    PHOENIX::DSL::EmitConfig stats_finish = finish;
    stats_finish.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    stats_finish.kernel_name = "reduce_stats_finish_complex";
    stats_finish.type_aliases = { { "$P", "float64 | float32" } };
    check( "reduce_stats_finish", stats_finish );
    stats_finish.kernel_name = "reduce_stats_finish_real";
    stats_finish.type_aliases = { { "$P", "float64 | float32 | float16" } };
    check( "reduce_stats_finish", stats_finish );

    {
        PHOENIX::DSL::EmitConfig g = { .kernel_name = "gather_region", .ceiling = fp32, .geometry = linear,
                                       .block_size = 256, .kind = PHOENIX::DSL::SkeletonKind::Linear };
        g.type_aliases = { { "$T", "complex64 | complex32" } };
        g.bake_set = { { "out_w", "4" }, { "full_w", "8" }, { "x0", "1" }, { "y0", "0" }, { "sx", "2" }, { "sy", "1" } };
        check( "gather_region", g );
        g.kernel_name = "gather_region_real";
        g.type_aliases = { { "$T", "float64 | float32 | float16" } };
        check( "gather_region", g );
    }

    check( "rng_gaussian", { .kernel_name = "rng_gaussian", .ceiling = fp32, .geometry = linear } );
    check( "rng_uniform", { .kernel_name = "rng_uniform", .ceiling = fp32, .geometry = linear } );
    PHOENIX::DSL::EmitConfig conv = { .kernel_name = "noise_convolve", .ceiling = fp32, .geometry = linear };
    conv.flag_defines = { { "PHOENIX_CONVOLVE_AXIS", "0" } };
    check( "noise_convolve", conv );
    conv.flag_defines = { { "PHOENIX_CONVOLVE_AXIS", "1" } };
    check( "noise_convolve", conv );
    check( "noise_scale", { .kernel_name = "noise_scale", .ceiling = fp32, .geometry = linear } );

    {
        std::string label = "s18 fp16 matrix buffer";
        const std::string src = readFile( std::string( PHOENIX_FIXTURES_DIR ) + "/fp16_matrix.dsl" );
        try {
            PHOENIX::DSL::EmitConfig cfg = { .kernel_name = "fp16_matrix",
                                             .ceiling = PHOENIX::DSL::PrecisionCeiling::FP16,
                                             .geometry = full };
            const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, "fp16_matrix", cfg );
            CHECK( k.source.find( "StructuredBuffer<half>" ) != std::string::npos,
                   ( label + ": matrix resolves to half" ).c_str() );
            (void)compileKernel( dev, k, "s18_fp16_matrix" );
            CHECK( true, ( label + " emits + compiles" ).c_str() );
        } catch ( const std::exception& e ) {
            CHECK( false, ( label + ": " + e.what() ).c_str() );
        }
    }

    {
        using namespace PHOENIX::System;
        const ScalarCatalog& cat = solverScalarCatalog();
        struct Fp16System {
            const char* name;
            const char* text;
        };
        const Fp16System fp16_systems[] = {
            { "gpscalar", kSystemSource_gpscalar },
            { "gptetm", kSystemSource_gptetm },
        };
        for ( const Fp16System& sys : fp16_systems ) {
            const std::string label = std::string( "s18 " ) + sys.name + " fp16";
            try {
                const SystemParseResult r = parseSystemSource( sys.text, sys.name );
                CHECK( r.ok(), ( label + ": system parses" ).c_str() );
                if ( !r.ok() ) continue;
                const KernelBlock* block = r.document.kernel( KernelKind::Compute );
                CHECK( block != nullptr, ( label + ": has a compute block" ).c_str() );
                if ( !block ) continue;
                const PHOENIX::DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
                PHOENIX::DSL::EmitConfig cfg = { .kernel_name = std::string( sys.name ) + "_fp16",
                                                 .ceiling = PHOENIX::DSL::PrecisionCeiling::FP16,
                                                 .geometry = { 96, 96, 1, 0, 98 } };
                cfg.flag_defines = { { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" } };
                const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel( src, cfg );
                CHECK( k.source.find( "StructuredBuffer<half>" ) != std::string::npos,
                       ( label + ": pump resolves to half" ).c_str() );
                (void)compileKernel( dev, k, "s18_" + std::string( sys.name ) + "_fp16" );
                CHECK( true, ( label + " emits + compiles" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( label + ": " + e.what() ).c_str() );
            }
        }
    }
}

#endif
