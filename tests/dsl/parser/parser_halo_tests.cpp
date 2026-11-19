/**
 * @file parser_halo_tests.cpp
 * @brief Halo-map, strided-reduce and fused-statistics checks against host references on the device.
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

/**
 * @brief True when both components of two values are bit-identical.
 * @param[in] a [const C2&] First value.
 * @param[in] b [const C2&] Second value.
  * @return [bool] True when both components are equal.
 */

static bool sameC2( const C2& a, const C2& b ) {
    return a.re == b.re && a.im == b.im;
}

/**
 * @brief Builds the halo span map in dir/src_off/dst_off/len form.
 * @param[in] subgrid_cols [int] Interior columns of one subgrid.
 * @param[in] subgrid_rows [int] Interior rows of one subgrid.
 * @param[in] halo [int] Halo width in cells.
  * @return [std::vector<int>] The span map, four ints (dir, src_off, dst_off, len) per span.
 * @note Must stay in sync with the production halo-map builder; the DSL kernel reads
 * this map unchanged.
 */
static std::vector<int> buildHaloMapHost( int subgrid_cols, int subgrid_rows, int halo ) {
    std::vector<int> map;
    const int width = subgrid_cols + 2 * halo;
    for ( int dr = -1; dr <= 1; ++dr ) {
        for ( int dc = -1; dc <= 1; ++dc ) {
            if ( dc == 0 && dr == 0 ) continue;
            const auto d = []( int a, int b ) { return a == b ? 1 : 0; };
            const int fr0 = d( -1, dr ) * subgrid_rows + ( 1 - d( -1, dr ) ) * halo;
            const int fr1 = ( d( 0, dr ) + d( -1, dr ) ) * subgrid_rows + halo + d( dr, 1 ) * halo;
            const int fc0 = d( -1, dc ) * subgrid_cols + ( 1 - d( -1, dc ) ) * halo;
            const int fc1 = ( d( 0, dc ) + d( -1, dc ) ) * subgrid_cols + halo + d( dc, 1 ) * halo;
            const int tr0 = d( 1, dr ) * subgrid_rows + ( 1 - d( -1, dr ) ) * halo;
            const int tc0 = d( 1, dc ) * subgrid_cols + ( 1 - d( -1, dc ) ) * halo;
            const int dir = ( dr + 1 ) * 3 + ( dc + 1 );
            const int len = fc1 - fc0;
            for ( int i = 0; i < fr1 - fr0; ++i ) {
                map.push_back( dir );
                map.push_back( ( fr0 + i ) * width + fc0 );
                map.push_back( ( tr0 + i ) * width + tc0 );
                map.push_back( len );
            }
        }
    }
    return map;
}

/**
 * @brief Copies the full grid into the subgrid interiors.
 * @param[in] full [const std::vector<C2>&] Full-grid values, row-major.
 * @param[out] subgrids [std::vector<std::vector<C2>>&] Per-subgrid padded buffers; interiors are overwritten.
 * @param[in] full_cols [int] Columns of the full grid.
 * @param[in] full_rows [int] Rows of the full grid.
 * @param[in] subgrids_columns [int] Number of subgrids along the column direction.
 * @param[in] subgrids_rows [int] Number of subgrids along the row direction.
 * @param[in] subgrid_cols [int] Interior columns of one subgrid.
 * @param[in] subgrid_rows [int] Interior rows of one subgrid.
 * @param[in] halo [int] Halo width in cells.
 */
static void refFullGridToHalos( const std::vector<C2>& full, std::vector<std::vector<C2>>& subgrids,
                                int full_cols, int full_rows, int subgrids_columns, int subgrids_rows,
                                int subgrid_cols, int subgrid_rows, int halo ) {
    const int W = subgrid_cols + 2 * halo;
    for ( int i = 0; i < full_cols * full_rows; ++i ) {
        const int r = i / full_cols;
        const int c = i % full_cols;
        const int R = r / subgrid_rows;
        const int C = c / subgrid_cols;
        const int sg = R * subgrids_columns + C;
        const int rs = halo + r % subgrid_rows;
        const int cs = halo + c % subgrid_cols;
        subgrids[sg][rs * W + cs] = full[i];
    }
}

/**
 * @brief Copies each subgrid's halo from its neighbour, optionally periodic.
 * @param[in,out] subgrids [std::vector<std::vector<C2>>&] Per-subgrid padded buffers whose halos are filled from neighbouring interiors.
 * @param[in] map [const std::vector<int>&] Halo span map in dir/src_off/dst_off/len form.
 * @param[in] subgrids_columns [int] Number of subgrids along the column direction.
 * @param[in] subgrids_rows [int] Number of subgrids along the row direction.
 * @param[in] subgrid_cols [int] Interior columns of one subgrid.
 * @param[in] subgrid_rows [int] Interior rows of one subgrid.
 * @param[in] halo [int] Halo width in cells.
 * @param[in] periodic_x [bool] True when the grid wraps along x.
 * @param[in] periodic_y [bool] True when the grid wraps along y.
 */
static void refSyncHalos( std::vector<std::vector<C2>>& subgrids, const std::vector<int>& map,
                          int subgrids_columns, int subgrids_rows, int subgrid_cols, int subgrid_rows,
                          int halo, bool periodic_x, bool periodic_y ) {
    const int halo_num = (int)map.size() / 4;
    for ( int sg = 0; sg < subgrids_rows * subgrids_columns; ++sg ) {
        const int R = sg / subgrids_columns;
        const int C = sg % subgrids_columns;
        for ( int e = 0; e < halo_num; ++e ) {
            const int s = e * 4;
            const int dir = map[s];
            const int src_off = map[s + 1], dst_off = map[s + 2], len = map[s + 3];
            const int dr = dir / 3 - 1;
            const int dc = dir % 3 - 1;
            if ( ( !periodic_x && ( C + dc < 0 || C + dc >= subgrids_columns ) ) ||
                 ( !periodic_y && ( R + dr < 0 || R + dr >= subgrids_rows ) ) ) {
                for ( int k = 0; k < len; ++k ) subgrids[sg][dst_off + k] = C2{ 0.0f, 0.0f };
            } else {
                const unsigned int r_new = (unsigned int)( R + dr ) % (unsigned int)subgrids_rows;
                const unsigned int c_new = (unsigned int)( C + dc ) % (unsigned int)subgrids_columns;
                for ( int k = 0; k < len; ++k )
                    subgrids[sg][dst_off + k] = subgrids[r_new * subgrids_columns + c_new][src_off + k];
            }
        }
    }
}

/**
 * @brief Gathers the subgrid interiors back into the full grid.
 * @param[in] subgrids [const std::vector<std::vector<C2>>&] Per-subgrid padded buffers whose interiors are gathered.
 * @param[out] full [std::vector<C2>&] Receives the gathered full grid, row-major.
 * @param[in] full_cols [int] Columns of the full grid.
 * @param[in] full_rows [int] Rows of the full grid.
 * @param[in] subgrids_columns [int] Number of subgrids along the column direction.
 * @param[in] subgrids_rows [int] Number of subgrids along the row direction.
 * @param[in] subgrid_cols [int] Interior columns of one subgrid.
 * @param[in] subgrid_rows [int] Interior rows of one subgrid.
 * @param[in] halo [int] Halo width in cells.
 */
static void refHaloGridToFull( const std::vector<std::vector<C2>>& subgrids, std::vector<C2>& full,
                               int full_cols, int full_rows, int subgrids_columns, int subgrids_rows,
                               int subgrid_cols, int subgrid_rows, int halo ) {
    const int W = subgrid_cols + 2 * halo;
    for ( int i = 0; i < full_cols * full_rows; ++i ) {
        const int r = i / full_cols;
        const int c = i % full_cols;
        const int R = r / subgrid_rows;
        const int C = c / subgrid_cols;
        const int sg = R * subgrids_columns + C;
        const int rs = halo + r % subgrid_rows;
        const int cs = halo + c % subgrid_cols;
        full[i] = subgrids[sg][rs * W + cs];
    }
}

/**
 * @brief Reduces the subgrid interiors only, excluding the halo padding.
 * The halos are filled with huge garbage, so a halo-inclusive kernel would fail
 * loudly instead of drifting.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 */
void roundTripStridedReduce( const Device& dev ) {
    std::printf( "-- device: strided interior reduce (excludes halo) --\n" );
    const int subgrid_cols = 4, subgrid_rows = 4, halo = 1;
    const int W = subgrid_cols + 2 * halo;
    const int padded = W * ( subgrid_rows + 2 * halo );
    const int count = subgrid_rows * subgrid_cols;
    const int block = 256;
    const int num_blocks = ( count + block - 1 ) / block;

    std::vector<C2> host( padded );
    for ( int i = 0; i < padded; ++i ) host[i] = C2{ 1e6f, -1e6f };
    double expect = 0.0;
    for ( int r = 0; r < subgrid_rows; ++r )
        for ( int c = 0; c < subgrid_cols; ++c ) {
            const float v = float( r * subgrid_cols + c + 1 );
            host[( halo + r ) * W + ( halo + c )] = C2{ v, -0.5f * v };
            expect += double( v ) * v + double( 0.5f * v ) * ( 0.5f * v );
        }

    PHOENIX::DSL::EmitConfig cfg;
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.kind = PHOENIX::DSL::SkeletonKind::Linear;
    cfg.block_size = block;
    cfg.geometry = { count, 1, 0, 0, count };
    cfg.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "1" },
                         { "PHOENIX_REDUCE_COLS", std::to_string( subgrid_cols ) },
                         { "PHOENIX_REDUCE_STRIDE", std::to_string( W ) } };
    cfg.kernel_name = "reduce_blocks_abs2_complex";
    const PHOENIX::DSL::DslKernel kBlocks = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/reduce_blocks_abs2_complex.dsl" ), "reduce_blocks_abs2_complex", cfg );

    PHOENIX::DSL::EmitConfig fcfg;
    fcfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    fcfg.kind = PHOENIX::DSL::SkeletonKind::Linear;
    fcfg.block_size = block;
    fcfg.geometry = { num_blocks, 1, 0, 0, num_blocks };
    fcfg.kernel_name = "reduce_finish_real";
    const PHOENIX::DSL::DslKernel kFinish = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/reduce_finish_real.dsl" ), "reduce_finish_real", fcfg );

    CompiledKernel ckBlocks = compileKernel( dev, kBlocks, "s19_reduce_blocks_strided" );
    CompiledKernel ckFinish = compileKernel( dev, kFinish, "s19_reduce_finish_strided" );

    void* data_dev = nullptr;
    void* part_dev = nullptr;
    cudaCheck( cudaMalloc( &data_dev, padded * sizeof( C2 ) ), "malloc reduce data" );
    cudaCheck( cudaMalloc( &part_dev, num_blocks * sizeof( float ) ), "malloc reduce partials" );
    cudaCheck( cudaMemcpy( data_dev, host.data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy reduce data" );

    void* interior = reinterpret_cast<void*>( reinterpret_cast<char*>( data_dev ) + ( halo * W + halo ) * sizeof( C2 ) );

    OwnedArgVectors owned1, owned2;
    auto p1 = makeLaunchPlan( kBlocks, { { "data", interior }, { "partials", part_dev } }, count, {}, owned1 );
    launch( ckBlocks.module, ckBlocks.entry.c_str(), num_blocks, p1.pointers() );
    auto p2 = makeLaunchPlan( kFinish, { { "partials", part_dev }, { "out", part_dev } }, num_blocks, {}, owned2 );
    launch( ckFinish.module, ckFinish.entry.c_str(), 1, p2.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync strided reduce" );

    float result = 0.0f;
    cudaCheck( cudaMemcpy( &result, part_dev, sizeof( float ), cudaMemcpyDeviceToHost ), "pull reduce partial" );
    const double rel = std::abs( double( result ) - expect ) / std::max( 1.0, std::abs( expect ) );
    CHECK( rel < 1e-4, "strided reduce excludes halos and matches host interior sum" );

    cudaFree( data_dev );
    cudaFree( part_dev );
}

/**
 * @brief Compares the fused stats reduction with a host reference and the old path.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 */
void roundTripFusedStats( const Device& dev ) {
    std::printf( "-- device: fused stats reduction A/B --\n" );
    const int count = 1024;
    const int block = 256;
    const int num_blocks = ( count + block - 1 ) / block;
    constexpr int kCh = PHOENIX::Reduce::kStatsChannelCount;
    const int partial_count = num_blocks * kCh;

    std::vector<C2> host( count );
    for ( int i = 0; i < count; ++i )
        host[i] = C2{ std::sin( 0.1f * i ) * ( 1.0f + 0.01f * i ),
                      std::cos( 0.07f * i ) * ( 0.5f - 0.002f * i ) };

    double e_abs2_min = 1e300, e_abs2_max = -1e300;
    double e_re_min = 1e300, e_re_max = -1e300;
    double e_im_min = 1e300, e_im_max = -1e300, e_abs_sum = 0.0;
    for ( const C2& z : host ) {
        const double a2 = double( z.re ) * z.re + double( z.im ) * z.im;
        e_abs2_min = std::min( e_abs2_min, a2 ); e_abs2_max = std::max( e_abs2_max, a2 );
        e_re_min = std::min( e_re_min, double( z.re ) ); e_re_max = std::max( e_re_max, double( z.re ) );
        e_im_min = std::min( e_im_min, double( z.im ) ); e_im_max = std::max( e_im_max, double( z.im ) );
        e_abs_sum += std::sqrt( a2 );
    }

    void* data_dev = nullptr;
    void* part_dev = nullptr;
    cudaCheck( cudaMalloc( &data_dev, count * sizeof( C2 ) ), "malloc stats data" );
    cudaCheck( cudaMalloc( &part_dev, partial_count * sizeof( float ) ), "malloc stats partials" );
    cudaCheck( cudaMemcpy( data_dev, host.data(), count * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy stats data" );

    const auto linearCfg = [&]( const char* name, int row ) {
        PHOENIX::DSL::EmitConfig c;
        c.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        c.kind = PHOENIX::DSL::SkeletonKind::Linear;
        c.block_size = block;
        c.geometry = { row, 1, 0, 0, row };
        c.kernel_name = name;
        return c;
    };
    const std::string kernels_dir = std::string( PHOENIX_KERNELS_DIR ) + "/";

    PHOENIX::DSL::EmitConfig bcfg = linearCfg( "reduce_stats_blocks_complex", count );
    bcfg.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
    bcfg.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" } };
    const PHOENIX::DSL::DslKernel kStatsBlocks = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_stats_blocks.dsl" ), "reduce_stats_blocks", bcfg );
    PHOENIX::DSL::EmitConfig fcfg = linearCfg( "reduce_stats_finish_complex", num_blocks );
    fcfg.type_aliases = { { "$P", "float64 | float32" } };
    fcfg.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    const PHOENIX::DSL::DslKernel kStatsFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_stats_finish.dsl" ), "reduce_stats_finish", fcfg );
    CompiledKernel ckSB = compileKernel( dev, kStatsBlocks, "s20_stats_blocks" );
    CompiledKernel ckSF = compileKernel( dev, kStatsFinish, "s20_stats_finish" );
    {
        OwnedArgVectors o1, o2;
        auto p1 = makeLaunchPlan( kStatsBlocks, { { "data", data_dev }, { "partials", part_dev } }, count, {}, o1 );
        launch( ckSB.module, ckSB.entry.c_str(), num_blocks, p1.pointers() );
        auto p2 = makeLaunchPlan( kStatsFinish, { { "partials", part_dev }, { "out", part_dev } }, num_blocks, {}, o2 );
        launch( ckSF.module, ckSF.entry.c_str(), 1, p2.pointers() );
    }
    cudaCheck( cudaDeviceSynchronize(), "sync fused stats" );
    float fused[kCh] = {};
    cudaCheck( cudaMemcpy( fused, part_dev, sizeof( fused ), cudaMemcpyDeviceToHost ), "pull fused stats" );

    PHOENIX::DSL::EmitConfig ef = linearCfg( "reduce_extrema_finish", num_blocks );
    ef.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    const PHOENIX::DSL::DslKernel kExtFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_extrema_finish.dsl" ), "reduce_extrema_finish", ef );
    CompiledKernel ckExtF = compileKernel( dev, kExtFinish, "s20_extrema_finish" );
    const auto runExtrema = [&]( int map_id ) -> std::pair<double, double> {
        PHOENIX::DSL::EmitConfig ec = linearCfg( ( "reduce_extrema_blocks_complex_map" + std::to_string( map_id ) ).c_str(), count );
        ec.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
        ec.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" }, { "PHOENIX_REDUCE_MAP", std::to_string( map_id ) } };
        const PHOENIX::DSL::DslKernel kb = PHOENIX::DSL::emitKernel(
            readFile( kernels_dir + "reduce_extrema_blocks.dsl" ), "reduce_extrema_blocks", ec );
        CompiledKernel cb = compileKernel( dev, kb, "s20_extrema_blocks" + std::to_string( map_id ) );
        void* ext_part = nullptr;
        cudaCheck( cudaMalloc( &ext_part, 2u * num_blocks * sizeof( float ) ), "malloc extrema partials" );
        {
            OwnedArgVectors o1, o2;
            auto p1 = makeLaunchPlan( kb, { { "data", data_dev }, { "partials", ext_part } }, count, {}, o1 );
            launch( cb.module, cb.entry.c_str(), num_blocks, p1.pointers() );
            auto p2 = makeLaunchPlan( kExtFinish, { { "partials", ext_part }, { "out", ext_part } }, num_blocks, {}, o2 );
            launch( ckExtF.module, ckExtF.entry.c_str(), 1, p2.pointers() );
        }
        cudaCheck( cudaDeviceSynchronize(), "sync extrema" );
        float pair[2] = { 0.0f, 0.0f };
        cudaCheck( cudaMemcpy( pair, ext_part, sizeof( pair ), cudaMemcpyDeviceToHost ), "pull extrema pair" );
        cudaFree( ext_part );
        return { double( pair[0] ), double( pair[1] ) };
    };
    const auto [o_abs2_lo, o_abs2_hi] = runExtrema( 0 );
    const auto [o_re_lo, o_re_hi]     = runExtrema( 1 );
    const auto [o_im_lo, o_im_hi]     = runExtrema( 2 );
    (void)o_abs2_lo;

    PHOENIX::DSL::EmitConfig acfg = linearCfg( "reduce_blocks_abs_complex", count );
    acfg.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" } };
    const PHOENIX::DSL::DslKernel kAbs = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_blocks_abs_complex.dsl" ), "reduce_blocks_abs_complex", acfg );
    PHOENIX::DSL::EmitConfig af = linearCfg( "reduce_finish_real", num_blocks );
    const PHOENIX::DSL::DslKernel kAbsFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_finish_real.dsl" ), "reduce_finish_real", af );
    CompiledKernel ckAbs = compileKernel( dev, kAbs, "s20_abs_blocks" );
    CompiledKernel ckAbsF = compileKernel( dev, kAbsFinish, "s20_abs_finish" );
    void* abs_part = nullptr;
    cudaCheck( cudaMalloc( &abs_part, num_blocks * sizeof( float ) ), "malloc abs partials" );
    {
        OwnedArgVectors o1, o2;
        auto p1 = makeLaunchPlan( kAbs, { { "data", data_dev }, { "partials", abs_part } }, count, {}, o1 );
        launch( ckAbs.module, ckAbs.entry.c_str(), num_blocks, p1.pointers() );
        auto p2 = makeLaunchPlan( kAbsFinish, { { "partials", abs_part }, { "out", abs_part } }, num_blocks, {}, o2 );
        launch( ckAbsF.module, ckAbsF.entry.c_str(), 1, p2.pointers() );
    }
    cudaCheck( cudaDeviceSynchronize(), "sync abs" );
    float old_abs_sum = 0.0f;
    cudaCheck( cudaMemcpy( &old_abs_sum, abs_part, sizeof( float ), cudaMemcpyDeviceToHost ), "pull abs sum" );
    cudaFree( abs_part );

    const auto close = []( double a, double b ) { return std::abs( a - b ) <= 1e-4 * std::max( 1.0, std::abs( b ) ); };
    CHECK( close( fused[0], e_abs2_min ), "fused stats abs2 min matches host reference" );
    CHECK( close( fused[1], e_abs2_max ), "fused stats abs2 max matches host reference" );
    CHECK( close( fused[2], e_re_min ),   "fused stats Re min matches host reference" );
    CHECK( close( fused[3], e_re_max ),   "fused stats Re max matches host reference" );
    CHECK( close( fused[4], e_im_min ),   "fused stats Im min matches host reference" );
    CHECK( close( fused[5], e_im_max ),   "fused stats Im max matches host reference" );
    CHECK( close( fused[6], e_abs_sum ),  "fused stats sum|z| matches host reference" );
    CHECK( close( fused[1], o_abs2_hi ),  "fused stats abs2 max matches the extrema reduction" );
    CHECK( close( fused[2], o_re_lo ) && close( fused[3], o_re_hi ), "fused stats Re range matches the extrema reduction" );
    CHECK( close( fused[4], o_im_lo ) && close( fused[5], o_im_hi ), "fused stats Im range matches the extrema reduction" );
    CHECK( close( fused[6], double( old_abs_sum ) ), "fused stats sum|z| matches the abs reduction" );

    cudaFree( data_dev );
    cudaFree( part_dev );
}

/**
 * @brief Checks that the span map tiles the halo ring exactly once for every layout.
 */
void unitHaloMapSpans() {
    std::printf( "-- host: halo span map coverage (layouts x halo) --\n" );
    const struct { int cols, rows, halo; } cases[] = {
        { 5, 1, 1 }, { 1, 5, 1 }, { 2, 3, 1 }, { 3, 3, 2 }, { 4, 2, 3 }, { 8, 8, 1 },
    };
    for ( const auto& c : cases ) {
        const int subgrid_cols = c.cols, subgrid_rows = c.rows, halo = c.halo;
        const int W = subgrid_cols + 2 * halo;
        const int padded = W * ( subgrid_rows + 2 * halo );
        const std::string tag = std::to_string( c.cols ) + "x" + std::to_string( c.rows ) + " h" + std::to_string( halo );
        const std::vector<int> map = buildHaloMapHost( subgrid_cols, subgrid_rows, halo );
        const int spans = (int)map.size() / 4;
        CHECK( spans == 2 * subgrid_rows + 6 * halo, ( "halo span count " + tag ).c_str() );

        std::vector<int> cover( padded, 0 );
        bool in_bounds = true;
        for ( int e = 0; e < spans; ++e ) {
            const int s = e * 4;
            const int dir = map[s];
            const int src_off = map[s + 1], dst_off = map[s + 2], len = map[s + 3];
            if ( dir < 0 || dir > 8 || dir == 4 ) in_bounds = false;
            for ( int k = 0; k < len; ++k ) {
                if ( dst_off + k < 0 || dst_off + k >= padded ) in_bounds = false;
                else cover[dst_off + k]++;
                if ( src_off + k < 0 || src_off + k >= padded ) in_bounds = false;
            }
        }
        CHECK( in_bounds, ( "halo span offsets in bounds " + tag ).c_str() );

        int bad = 0;
        for ( int i = 0; i < padded; ++i ) {
            const int r = i / W, col = i % W;
            const bool interior = r >= halo && r < halo + subgrid_rows && col >= halo && col < halo + subgrid_cols;
            if ( !interior && cover[i] != 1 ) ++bad;
            if ( interior && cover[i] != 0 ) ++bad;
        }
        CHECK( bad == 0, ( "halo ring tiled exactly once " + tag ).c_str() );
    }
}

/**
 * @brief Compares the halo, scatter and gather kernels with host references.
 * Pure data movement, so the comparison is bit-exact. The device map is the
 * per-element expansion production uploads while the host reference consumes the
 * span form, so the A/B also proves the expansion.
 * @param[in] dev [const Device&] Initialised CUDA device and context the kernels are compiled and launched on.
 */
void roundTripHalo( const Device& dev ) {
    std::printf( "-- device: halo A/B round-trip (2x3 subgrids, periodic + non-periodic) --\n" );

    const int full_cols = 12, full_rows = 8;
    const int subgrids_columns = 3, subgrids_rows = 2;
    const int subgrid_cols = full_cols / subgrids_columns;
    const int subgrid_rows = full_rows / subgrids_rows;
    const int halo = 1;
    const int W = subgrid_cols + 2 * halo;
    const int padded = W * ( subgrid_rows + 2 * halo );
    const int full_n = full_cols * full_rows;
    const int S = subgrids_columns * subgrids_rows;
    const std::vector<int> map = buildHaloMapHost( subgrid_cols, subgrid_rows, halo );
    const int halo_num = (int)map.size() / 4;
    const std::vector<int> copies = PHOENIX::buildHaloCopies( subgrid_rows, subgrid_cols, halo,
                                                              subgrids_columns, subgrids_rows );
    const int copy_num = (int)copies.size() / PHOENIX::kHaloCopyStride;
    {
        int span_elems = 0;
        for ( int e = 0; e < halo_num; ++e ) span_elems += map[e * 4 + 3];
        CHECK( copy_num == span_elems * S, "halo copy list covers every span element of every subgrid" );
    }

    std::vector<C2> full( full_n );
    for ( int i = 0; i < full_n; ++i ) full[i] = C2{ float( i ), float( -i ) };
    auto makeSubgrids = [&]() {
        std::vector<std::vector<C2>> sg( S, std::vector<C2>( padded ) );
        for ( int g = 0; g < S; ++g )
            for ( int i = 0; i < padded; ++i ) sg[g][i] = C2{ float( g * 1000 + i ), float( -( g * 1000 + i ) ) };
        return sg;
    };

    auto refA = makeSubgrids();
    refFullGridToHalos( full, refA, full_cols, full_rows, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo );

    PHOENIX::DSL::EmitConfig cfg;
    cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    cfg.type_aliases = { { "$T", "complex64 | complex32" } };
    cfg.kernel_name = "halo_to_subgrid";
    cfg.geometry = { full_cols, full_rows, 0, 0, full_cols, subgrid_cols, subgrid_rows, subgrids_columns, subgrids_rows, halo };
    const PHOENIX::DSL::DslKernel kToSub = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_to_subgrid.dsl" ), "halo_to_subgrid", cfg );

    cfg.kernel_name = "halo_sync";
    cfg.geometry = { copy_num, 1, 0, 0, copy_num, subgrid_cols, subgrid_rows, subgrids_columns, subgrids_rows, halo };
    cfg.flag_defines = { { "PHOENIX_PERIODIC_X", "0" }, { "PHOENIX_PERIODIC_Y", "0" } };
    const PHOENIX::DSL::DslKernel kSyncNp = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_sync.dsl" ), "halo_sync", cfg );
    cfg.flag_defines = { { "PHOENIX_PERIODIC_X", "1" }, { "PHOENIX_PERIODIC_Y", "1" } };
    const PHOENIX::DSL::DslKernel kSyncP = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_sync.dsl" ), "halo_sync", cfg );

    cfg.kernel_name = "halo_to_full";
    cfg.geometry = { full_cols, full_rows, 0, 0, full_cols, subgrid_cols, subgrid_rows, subgrids_columns, subgrids_rows, halo };
    cfg.flag_defines.clear();
    const PHOENIX::DSL::DslKernel kToFull = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_to_full.dsl" ), "halo_to_full", cfg );

    CompiledKernel ckToSub = compileKernel( dev, kToSub, "s16_halo_to_subgrid" );
    CompiledKernel ckSyncNp = compileKernel( dev, kSyncNp, "s16_halo_sync_np" );
    CompiledKernel ckSyncP = compileKernel( dev, kSyncP, "s16_halo_sync_p" );
    CompiledKernel ckToFull = compileKernel( dev, kToFull, "s16_halo_to_full" );

    std::vector<void*> sub_dev( S ), subB_dev( S );
    for ( int g = 0; g < S; ++g ) {
        cudaCheck( cudaMalloc( &sub_dev[g], padded * sizeof( C2 ) ), "cudaMalloc subgrid A" );
        cudaCheck( cudaMalloc( &subB_dev[g], padded * sizeof( C2 ) ), "cudaMalloc subgrid B" );
    }
    void* ptrs_dev = nullptr, *ptrsB_dev = nullptr, *full_dev = nullptr, *full_out_dev = nullptr, *map_dev = nullptr;
    cudaCheck( cudaMalloc( &ptrs_dev, S * sizeof( void* ) ), "cudaMalloc ptrs A" );
    cudaCheck( cudaMalloc( &ptrsB_dev, S * sizeof( void* ) ), "cudaMalloc ptrs B" );
    cudaCheck( cudaMalloc( &full_dev, full_n * sizeof( C2 ) ), "cudaMalloc full" );
    cudaCheck( cudaMalloc( &full_out_dev, full_n * sizeof( C2 ) ), "cudaMalloc full out" );
    cudaCheck( cudaMalloc( &map_dev, copies.size() * sizeof( int ) ), "cudaMalloc halo map" );

    auto devB = makeSubgrids();
    for ( int g = 0; g < S; ++g )
        cudaCheck( cudaMemcpy( subB_dev[g], devB[g].data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy subgrid B" );
    std::vector<void*> ptrsB_host( S );
    for ( int g = 0; g < S; ++g ) ptrsB_host[g] = subB_dev[g];
    cudaCheck( cudaMemcpy( ptrsB_dev, ptrsB_host.data(), S * sizeof( void* ), cudaMemcpyHostToDevice ), "copy ptrs B" );
    cudaCheck( cudaMemcpy( full_dev, full.data(), full_n * sizeof( C2 ), cudaMemcpyHostToDevice ), "copy full" );

    OwnedArgVectors owned1;
    auto plan1 = makeLaunchPlan( kToSub, { { "full_grid", full_dev }, { "subgrids", ptrsB_dev } }, 0, {}, owned1 );
    launch( ckToSub.module, ckToSub.entry.c_str(), ( full_n + 255 ) / 256, plan1.pointers() );
    cudaCheck( cudaDeviceSynchronize(), "sync halo_to_subgrid" );
    for ( int g = 0; g < S; ++g )
        cudaCheck( cudaMemcpy( devB[g].data(), subB_dev[g], padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull subgrid B" );

    int sub_mismatch = 0;
    for ( int g = 0; g < S; ++g )
        for ( int i = 0; i < padded; ++i )
            if ( !sameC2( devB[g][i], refA[g][i] ) ) ++sub_mismatch;
    CHECK( sub_mismatch == 0, "halo_to_subgrid matches full_grid_to_halo_grid bit-exact" );

    for ( const bool periodic : { false, true } ) {
        for ( int g = 0; g < S; ++g )
            cudaCheck( cudaMemcpy( subB_dev[g], devB[g].data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "re-upload subgrid B" );
        cudaCheck( cudaMemcpy( map_dev, copies.data(), copies.size() * sizeof( int ), cudaMemcpyHostToDevice ), "copy map" );

        std::vector<std::vector<C2>> ref = devB;
        refSyncHalos( ref, map, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo, periodic, periodic );

        OwnedArgVectors owned2;
        const CompiledKernel& ckSync = periodic ? ckSyncP : ckSyncNp;
        const PHOENIX::DSL::DslKernel& kSync = periodic ? kSyncP : kSyncNp;
        auto plan2 = makeLaunchPlan( kSync, { { "subgrids", ptrsB_dev }, { "halo_map", map_dev } }, 0, {}, owned2 );
        launch( ckSync.module, ckSync.entry.c_str(), ( copy_num + 255 ) / 256, plan2.pointers() );

        cudaCheck( cudaDeviceSynchronize(), "sync halo_sync" );
        std::vector<std::vector<C2>> dev_synced( S, std::vector<C2>( padded ) );
        for ( int g = 0; g < S; ++g )
            cudaCheck( cudaMemcpy( dev_synced[g].data(), subB_dev[g], padded * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull synced subgrid" );

        int sync_mismatch = 0;
        for ( int g = 0; g < S; ++g )
            for ( int i = 0; i < padded; ++i )
                if ( !sameC2( dev_synced[g][i], ref[g][i] ) ) ++sync_mismatch;
        const std::string sync_msg = "halo_sync matches synchronize_halos bit-exact (periodic="
                                     + std::string( periodic ? "1" : "0" ) + ")";
        CHECK( sync_mismatch == 0, sync_msg.c_str() );
    }

    {
        std::vector<C2> ref_full( full_n );
        refHaloGridToFull( devB, ref_full, full_cols, full_rows, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo );

        for ( int g = 0; g < S; ++g )
            cudaCheck( cudaMemcpy( subB_dev[g], devB[g].data(), padded * sizeof( C2 ), cudaMemcpyHostToDevice ), "re-upload for toFull" );

        OwnedArgVectors owned3;
        auto plan3 = makeLaunchPlan( kToFull, { { "subgrids", ptrsB_dev }, { "full_grid", full_out_dev } }, 0, {}, owned3 );
        launch( ckToFull.module, ckToFull.entry.c_str(), ( full_n + 255 ) / 256, plan3.pointers() );
        cudaCheck( cudaDeviceSynchronize(), "sync halo_to_full" );
        std::vector<C2> dev_full( full_n );
        cudaCheck( cudaMemcpy( dev_full.data(), full_out_dev, full_n * sizeof( C2 ), cudaMemcpyDeviceToHost ), "pull full" );

        int full_mismatch = 0;
        for ( int i = 0; i < full_n; ++i )
            if ( !sameC2( dev_full[i], ref_full[i] ) ) ++full_mismatch;
        CHECK( full_mismatch == 0, "halo_to_full matches halo_grid_to_full_grid bit-exact" );
    }

    for ( int g = 0; g < S; ++g ) {
        cudaFree( sub_dev[g] );
        cudaFree( subB_dev[g] );
    }
    cudaFree( ptrs_dev );
    cudaFree( ptrsB_dev );
    cudaFree( full_dev );
    cudaFree( full_out_dev );
    cudaFree( map_dev );
}

#endif
