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
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void roundTripStridedReduce( TestDevice& dev ) {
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
    cfg.target = dev.target();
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
    fcfg.target = dev.target();
    fcfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
    fcfg.kind = PHOENIX::DSL::SkeletonKind::Linear;
    fcfg.block_size = block;
    fcfg.geometry = { num_blocks, 1, 0, 0, num_blocks };
    fcfg.kernel_name = "reduce_finish_real";
    const PHOENIX::DSL::DslKernel kFinish = PHOENIX::DSL::emitKernel(
        readFile( std::string( PHOENIX_KERNELS_DIR ) + "/reduce_finish_real.dsl" ), "reduce_finish_real", fcfg );

    DeviceBuffer data_dev( dev, host, "reduce data" );
    DeviceBuffer part_dev( dev, num_blocks * sizeof( float ), "reduce partials" );

    void* interior = static_cast<char*>( data_dev.ptr() ) + ( halo * W + halo ) * sizeof( C2 );

    runKernel( dev, kBlocks, "s19_reduce_blocks_strided", { { "data", interior }, { "partials", part_dev.ptr() } }, count, {}, num_blocks );
    runKernel( dev, kFinish, "s19_reduce_finish_strided", { { "partials", part_dev.ptr() }, { "out", part_dev.ptr() } }, num_blocks, {}, 1 );

    const float result = part_dev.download<float>( 1 )[0];
    const double rel = std::abs( double( result ) - expect ) / std::max( 1.0, std::abs( expect ) );
    CHECK( rel < 1e-4, "strided reduce excludes halos and matches host interior sum" );
}

/**
 * @brief Runs one blocks-then-finish reduction pair on @p data and returns the finished partials.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 * @param[in] blocks [const PHOENIX::DSL::DslKernel&] Per-block reduction kernel.
 * @param[in] finish [const PHOENIX::DSL::DslKernel&] Final reduction kernel; reads and writes the partials buffer.
 * @param[in] tag [const std::string&] Name used for the compiled modules.
 * @param[in] data [DeviceBuffer&] Complex input.
 * @param[in] count [int] Number of elements in @p data.
 * @param[in] num_blocks [int] Number of reduction blocks.
 * @param[in] partial_floats [size_t] Size of the partials buffer in floats; the per-block kernel writes all of them.
 * @param[in] values [size_t] Number of floats to read back from the finished partials.
 * @return [std::vector<float>] The first @p values floats of the partials buffer.
 */
static std::vector<float> reduceTwoStage( TestDevice& dev, const PHOENIX::DSL::DslKernel& blocks,
                                          const PHOENIX::DSL::DslKernel& finish, const std::string& tag,
                                          DeviceBuffer& data, int count, int num_blocks, size_t partial_floats, size_t values ) {
    DeviceBuffer partials( dev, partial_floats * sizeof( float ), tag + " partials" );
    runKernel( dev, blocks, tag + "_blocks", { { "data", data.ptr() }, { "partials", partials.ptr() } }, count, {}, num_blocks );
    runKernel( dev, finish, tag + "_finish", { { "partials", partials.ptr() }, { "out", partials.ptr() } }, num_blocks, {}, 1 );
    return partials.download<float>( values );
}

/**
 * @brief Compares the fused stats reduction with a host reference and the old path.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void roundTripFusedStats( TestDevice& dev ) {
    std::printf( "-- device: fused stats reduction A/B --\n" );
    const int count = 1024;
    const int block = 256;
    const int num_blocks = ( count + block - 1 ) / block;
    constexpr int kCh = PHOENIX::Reduce::kStatsChannelCount;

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

    DeviceBuffer data_dev( dev, host, "stats data" );

    const auto linearCfg = [&]( const char* name, int row ) {
        PHOENIX::DSL::EmitConfig c;
        c.target = dev.target();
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
    const std::vector<float> fused = reduceTwoStage( dev, kStatsBlocks, kStatsFinish, "s20_stats", data_dev, count, num_blocks, size_t( num_blocks ) * kCh, kCh );

    PHOENIX::DSL::EmitConfig ef = linearCfg( "reduce_extrema_finish", num_blocks );
    ef.bake_set = { { "lo_init", "3.4028234663852886e+38" }, { "hi_init", "-3.4028234663852886e+38" } };
    const PHOENIX::DSL::DslKernel kExtFinish = PHOENIX::DSL::emitKernel(
        readFile( kernels_dir + "reduce_extrema_finish.dsl" ), "reduce_extrema_finish", ef );
    const auto runExtrema = [&]( int map_id ) -> std::pair<double, double> {
        PHOENIX::DSL::EmitConfig ec = linearCfg( ( "reduce_extrema_blocks_complex_map" + std::to_string( map_id ) ).c_str(), count );
        ec.type_aliases = { { "$T", "complex64 | complex32" }, { "$P", "float64 | float32" } };
        ec.flag_defines = { { "PHOENIX_REDUCE_STRIDED", "0" }, { "PHOENIX_REDUCE_MAP", std::to_string( map_id ) } };
        const PHOENIX::DSL::DslKernel kb = PHOENIX::DSL::emitKernel(
            readFile( kernels_dir + "reduce_extrema_blocks.dsl" ), "reduce_extrema_blocks", ec );
        const std::vector<float> pair = reduceTwoStage( dev, kb, kExtFinish, "s20_extrema" + std::to_string( map_id ), data_dev, count, num_blocks, 2u * num_blocks, 2 );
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
    const float old_abs_sum = reduceTwoStage( dev, kAbs, kAbsFinish, "s20_abs", data_dev, count, num_blocks, num_blocks, 1 )[0];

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
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void roundTripHalo( TestDevice& dev ) {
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
    cfg.target = dev.target();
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

    std::unique_ptr<TestKernel> ckToSub = dev.compile( kToSub, "s16_halo_to_subgrid" );
    std::unique_ptr<TestKernel> ckSyncNp = dev.compile( kSyncNp, "s16_halo_sync_np" );
    std::unique_ptr<TestKernel> ckSyncP = dev.compile( kSyncP, "s16_halo_sync_p" );
    std::unique_ptr<TestKernel> ckToFull = dev.compile( kToFull, "s16_halo_to_full" );

    auto devB = makeSubgrids();
    std::vector<std::unique_ptr<DeviceBuffer>> subB_dev;
    std::vector<std::uint64_t> subB_addresses;
    for ( int g = 0; g < S; ++g ) {
        subB_dev.push_back( std::make_unique<DeviceBuffer>( dev, devB[g], "subgrid B" ) );
        subB_addresses.push_back( reinterpret_cast<std::uint64_t>( subB_dev.back()->ptr() ) );
    }
    DeviceBuffer ptrsB_dev( dev, subB_addresses, "subgrid pointers B" );
    DeviceBuffer full_dev( dev, full, "full grid" );
    DeviceBuffer full_out_dev( dev, full_n * sizeof( C2 ), "full grid out" );
    DeviceBuffer map_dev( dev, copies, "halo map" );

    const auto uploadSubgrids = [&]() {
        for ( int g = 0; g < S; ++g ) subB_dev[g]->upload( devB[g] );
    };
    const auto downloadSubgrids = [&]() {
        std::vector<std::vector<C2>> out( S );
        for ( int g = 0; g < S; ++g ) out[g] = subB_dev[g]->download<C2>( padded );
        return out;
    };

    {
        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( dev, kToSub, { { "full_grid", full_dev.ptr() }, { "subgrids", ptrsB_dev.ptr() } }, 0, {}, owned );
        ckToSub->launch( ( full_n + 255 ) / 256, plan );
    }
    devB = downloadSubgrids();

    int sub_mismatch = 0;
    for ( int g = 0; g < S; ++g )
        for ( int i = 0; i < padded; ++i )
            if ( !sameC2( devB[g][i], refA[g][i] ) ) ++sub_mismatch;
    CHECK( sub_mismatch == 0, "halo_to_subgrid matches full_grid_to_halo_grid bit-exact" );

    for ( const bool periodic : { false, true } ) {
        uploadSubgrids();

        std::vector<std::vector<C2>> ref = devB;
        refSyncHalos( ref, map, subgrids_columns, subgrids_rows, subgrid_cols, subgrid_rows, halo, periodic, periodic );

        const PHOENIX::DSL::DslKernel& kSync = periodic ? kSyncP : kSyncNp;
        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( dev, kSync, { { "subgrids", ptrsB_dev.ptr() }, { "halo_map", map_dev.ptr() } }, 0, {}, owned );
        ( periodic ? ckSyncP : ckSyncNp )->launch( ( copy_num + 255 ) / 256, plan );

        const std::vector<std::vector<C2>> dev_synced = downloadSubgrids();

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

        uploadSubgrids();

        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( dev, kToFull, { { "subgrids", ptrsB_dev.ptr() }, { "full_grid", full_out_dev.ptr() } }, 0, {}, owned );
        ckToFull->launch( ( full_n + 255 ) / 256, plan );
        const std::vector<C2> dev_full = full_out_dev.download<C2>( full_n );

        int full_mismatch = 0;
        for ( int i = 0; i < full_n; ++i )
            if ( !sameC2( dev_full[i], ref_full[i] ) ) ++full_mismatch;
        CHECK( full_mismatch == 0, "halo_to_full matches halo_grid_to_full_grid bit-exact" );
    }
}

/**
 * @brief One axis' wall rule as the halo_sync kernel receives it.
 */
struct WallRule {
    int rule = 0;        ///< PHOENIX_WALL_*: 0 zero, 2 absorber, 3 Dirichlet, 4 Neumann.
    bool periodic = false; ///< PHOENIX_PERIODIC_*.
    float keep = 0.0f;   ///< Absorber: 1 - coefficient.
    float value = 0.0f;  ///< Dirichlet value.
    float slope = 0.0f;  ///< Neumann: flux times cell size.
};

/**
 * @brief Host evaluation of the wall rules of halo_sync, one ghost element per entry of the copy list.
 * A corner of an x wall whose y direction is a copy (periodic or a neighbouring subgrid) reads the row of its wrap
 * source inside the y neighbour; otherwise it reads the nearest interior row.
 * @param[in,out] subgrids [std::vector<std::vector<C2>>&] Padded subgrids; ghosts are overwritten, interiors are read.
 * @param[in] copies [const std::vector<int>&] Expanded copy list, four ints (dir, src_off, dst_off, subgrid) per element.
 * @param[in] n_c [int] Interior columns of a subgrid.
 * @param[in] n_r [int] Interior rows of a subgrid.
 * @param[in] halo [int] Halo width in cells.
 * @param[in] cols [int] Subgrids along x.
 * @param[in] rows [int] Subgrids along y.
 * @param[in] wx [const WallRule&] Rule of the x axis.
 * @param[in] wy [const WallRule&] Rule of the y axis.
 */
static void refWallHalo( std::vector<std::vector<C2>>& subgrids, const std::vector<int>& copies, int n_c, int n_r, int halo,
                         int cols, int rows, const WallRule& wx, const WallRule& wy ) {
    const int width = n_c + 2 * halo;
    for ( size_t e = 0; e + 3 < copies.size(); e += 4 ) {
        const int dir = copies[e], src_off = copies[e + 1], dst_off = copies[e + 2], sg = copies[e + 3];
        const int R = sg / cols, C = sg % cols, dr = dir / 3 - 1, dc = dir % 3 - 1;
        const int dst_row = dst_off / width, dst_col = dst_off % width;
        const bool x_wall = !wx.periodic && ( C + dc < 0 || C + dc >= cols );
        C2& out = subgrids[sg][dst_off];
        if ( x_wall ) {
            const bool y_copy = dr != 0 && ( wy.periodic || ( R + dr >= 0 && R + dr < rows ) );
            const std::vector<C2>& feed = y_copy ? subgrids[( ( R + dr + rows ) % rows ) * cols + C] : subgrids[sg];
            const int row_t = y_copy ? src_off / width : ( dr < 0 ? halo : ( dr > 0 ? n_r + halo - 1 : dst_row ) );
            const int adj = dc < 0 ? halo : n_c + halo - 1;
            if ( wx.rule == 2 ) {
                const C2 s = feed[row_t * width + adj];
                out = C2{ s.re * wx.keep, s.im * wx.keep };
            } else if ( wx.rule == 3 ) {
                out = C2{ wx.value, 0.0f };
            } else if ( wx.rule == 4 ) {
                const int col_m = dc < 0 ? 2 * halo - 1 - dst_col : 2 * ( n_c + halo ) - 1 - dst_col;
                const int depth = dc < 0 ? halo - dst_col : dst_col - ( n_c + halo ) + 1;
                const C2 s = feed[row_t * width + col_m];
                out = C2{ s.re + wx.slope * float( 2 * depth - 1 ), s.im };
            } else {
                out = C2{ 0.0f, 0.0f };
            }
        } else if ( !wy.periodic && ( R + dr < 0 || R + dr >= rows ) ) {
            if ( wy.rule == 0 ) {
                out = C2{ 0.0f, 0.0f };
                continue;
            }
            const int mirror = wy.rule == 4;
            const int row_ty = mirror ? ( dr < 0 ? 2 * halo - 1 - dst_row : 2 * ( n_r + halo ) - 1 - dst_row )
                                      : ( dr < 0 ? halo : n_r + halo - 1 );
            const int depth = dr < 0 ? halo - dst_row : dst_row - ( n_r + halo ) + 1;
            const int src_sg = dc == 0 ? sg : R * cols + int( unsigned( C + dc ) % unsigned( cols ) );
            const C2 s = subgrids[src_sg][row_ty * width + ( dc == 0 ? dst_col : src_off % width )];
            if ( wy.rule == 2 ) out = C2{ s.re * wy.keep, s.im * wy.keep };
            else if ( wy.rule == 3 ) out = C2{ wy.value, 0.0f };
            else out = C2{ s.re + wy.slope * float( 2 * depth - 1 ), s.im };
        } else {
            const int r_new = int( unsigned( R + dr ) % unsigned( rows ) );
            const int c_new = int( unsigned( C + dc ) % unsigned( cols ) );
            out = subgrids[r_new * cols + c_new][src_off];
        }
    }
}

/**
 * @brief Compares the halo_sync wall rules (zero, absorber, Dirichlet value, Neumann flux) with a host evaluation.
 * Every configuration runs on one subgrid and on a 2 x 2 layout, so the outer walls take the wall rule and the
 * interior seams still copy. The garbage the ghosts start from makes an untouched ghost fail loudly. A closed-form
 * check on one subgrid pins the meaning of the rules independently of the evaluation above: a Dirichlet ghost is
 * the value, a zero-flux ghost the mirror image of the interior across the wall face, a flux ghost the mirror image
 * plus flux * cell size * (2 depth - 1).
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void roundTripHaloWalls( TestDevice& dev ) {
    std::printf( "-- device: halo wall rules (Dirichlet value, Neumann flux, absorber, zero) --\n" );
    const int n_c = 6, n_r = 5, halo = 2, W = n_c + 2 * halo, padded = W * ( n_r + 2 * halo );

    struct Config {
        const char* name;
        WallRule x, y;
    };
    const WallRule zero{}, periodic{ 0, true };
    const std::vector<Config> configs = {
        { "dirichlet both", { 3, false, 0, 0.75f }, { 3, false, 0, -1.5f } },
        { "neumann zero flux both", { 4 }, { 4 } },
        { "neumann flux both", { 4, false, 0, 0, 0.03f }, { 4, false, 0, 0, -0.02f } },
        { "dirichlet x, neumann y", { 3, false, 0, 0.5f }, { 4, false, 0, 0, 0.02f } },
        { "neumann x, dirichlet y", { 4, false, 0, 0, -0.04f }, { 3, false, 0, 2.0f } },
        { "periodic x, neumann y", periodic, { 4, false, 0, 0, 0.05f } },
        { "neumann x, periodic y", { 4, false, 0, 0, 0.05f }, periodic },
        { "absorber x, zero y", { 2, false, 0.75f }, zero },
        { "zero x, absorber y", zero, { 2, false, 0.5f } },
    };
    const auto text = []( float v ) {
        char buf[48];
        std::snprintf( buf, sizeof( buf ), "%.9gf", double( v ) );
        std::string s = buf;
        if ( s.find_first_of( ".en" ) == std::string::npos ) s.insert( s.size() - 1, ".0" );
        return s;
    };

    int kernel_index = 0;
    for ( const int layout : { 1, 2 } ) {
        const int cols = layout, rows = layout, S = cols * rows;
        const std::vector<int> copies = PHOENIX::buildHaloCopies( n_r, n_c, halo, cols, rows );
        const int copy_num = int( copies.size() ) / PHOENIX::kHaloCopyStride;

        for ( const Config& cfg_def : configs ) {
            const auto defines = [&]( const char* a, const WallRule& w ) {
                const std::string p = std::string( "PHOENIX_WALL_" ) + a;
                return std::vector<std::pair<std::string, std::string>>{
                    { std::string( "PHOENIX_PERIODIC_" ) + a, w.periodic ? "1" : "0" },
                    { p, std::to_string( w.rule ) },
                    { p + "_VALUE", text( w.value ) },
                    { p + "_SLOPE", text( w.slope ) },
                    { std::string( "PHOENIX_ABSORBER_" ) + a, text( 1.0f - w.keep ) },
                    { std::string( "PHOENIX_ONE_" ) + a, "1.0f" } };
            };
            PHOENIX::DSL::EmitConfig cfg;
            cfg.target = dev.target();
            cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
            cfg.type_aliases = { { "$T", "complex64 | complex32" } };
            cfg.kernel_name = "halo_sync";
            cfg.geometry = { copy_num, 1, 0, 0, copy_num, n_c, n_r, cols, rows, halo };
            for ( const auto& kv : defines( "X", cfg_def.x ) ) cfg.flag_defines[kv.first] = kv.second;
            for ( const auto& kv : defines( "Y", cfg_def.y ) ) cfg.flag_defines[kv.first] = kv.second;
            const PHOENIX::DSL::DslKernel kSync = PHOENIX::DSL::emitKernel(
                readFile( std::string( PHOENIX_KERNELS_DIR ) + "/halo_sync.dsl" ), "halo_sync", cfg );
            std::unique_ptr<TestKernel> ck = dev.compile( kSync, "s25_halo_walls_" + std::to_string( kernel_index++ ) );

            std::vector<std::vector<C2>> host( S, std::vector<C2>( padded, C2{ 1.0e6f, -1.0e6f } ) );
            for ( int g = 0; g < S; ++g )
                for ( int r = 0; r < n_r; ++r )
                    for ( int c = 0; c < n_c; ++c )
                        host[g][( halo + r ) * W + halo + c] =
                            C2{ std::sin( 0.37f * float( r * n_c + c ) + float( g ) ), std::cos( 0.23f * float( r + 2 * c ) - float( g ) ) };

            std::vector<std::unique_ptr<DeviceBuffer>> bufs;
            std::vector<std::uint64_t> addresses;
            for ( int g = 0; g < S; ++g ) {
                bufs.push_back( std::make_unique<DeviceBuffer>( dev, host[g], "wall subgrid" ) );
                addresses.push_back( reinterpret_cast<std::uint64_t>( bufs.back()->ptr() ) );
            }
            DeviceBuffer ptrs( dev, addresses, "wall subgrid pointers" );
            DeviceBuffer map_dev( dev, copies, "wall halo map" );
            OwnedArgVectors owned;
            auto plan = makeLaunchPlan( dev, kSync, { { "subgrids", ptrs.ptr() }, { "halo_map", map_dev.ptr() } }, 0, {}, owned );
            ck->launch( ( copy_num + 255 ) / 256, plan );

            std::vector<std::vector<C2>> ref = host;
            refWallHalo( ref, copies, n_c, n_r, halo, cols, rows, cfg_def.x, cfg_def.y );
            double worst = 0.0;
            for ( int g = 0; g < S; ++g ) {
                const std::vector<C2> got = bufs[g]->download<C2>( padded );
                for ( int i = 0; i < padded; ++i ) {
                    const int r = i / W, c = i % W;
                    const bool corner = ( r < halo || r >= halo + n_r ) && ( c < halo || c >= halo + n_c );
                    if ( corner && layout == 2 ) continue;
                    worst = std::max( { worst, double( std::abs( got[i].re - ref[g][i].re ) ), double( std::abs( got[i].im - ref[g][i].im ) ) } );
                }
            }
            const std::string msg = std::string( "halo_sync walls: " ) + cfg_def.name + " matches the host rules ("
                                    + std::to_string( layout ) + "x" + std::to_string( layout ) + " subgrids)";
            CHECK( worst < 1.0e-5, msg.c_str() );

            if ( layout == 1 && std::string( cfg_def.name ) == "neumann flux both" ) {
                const std::vector<C2> got = bufs[0]->download<C2>( padded );
                const auto at = [&]( int r, int c ) { return got[( halo + r ) * W + halo + c]; };
                const float d1 = at( 2, -1 ).re - at( 2, 0 ).re, d2 = at( 2, -2 ).re - at( 2, 1 ).re;
                CHECK( std::abs( d1 - cfg_def.x.slope ) < 1.0e-5f, "neumann flux: first left ghost is the interior cell plus flux * dx" );
                CHECK( std::abs( d2 - 3.0f * cfg_def.x.slope ) < 1.0e-5f, "neumann flux: second left ghost mirrors the second cell, 3 half-cells out" );
                CHECK( std::abs( at( n_r, 3 ).re - at( n_r - 1, 3 ).re - cfg_def.y.slope ) < 1.0e-5f, "neumann flux: first bottom ghost is the interior cell plus flux * dy" );
            }
            if ( layout == 1 && std::string( cfg_def.name ) == "neumann zero flux both" ) {
                const std::vector<C2> got = bufs[0]->download<C2>( padded );
                const auto at = [&]( int r, int c ) { return got[( halo + r ) * W + halo + c]; };
                CHECK( at( 1, -1 ).re == at( 1, 0 ).re && at( 1, -2 ).re == at( 1, 1 ).re && at( 1, n_c ).re == at( 1, n_c - 1 ).re &&
                       at( -1, 2 ).im == at( 0, 2 ).im && at( n_r + 1, 2 ).im == at( n_r - 2, 2 ).im,
                       "zero-flux ghosts are the mirror image of the interior across the wall face" );
            }
        }
    }
}

/**
 * @brief Checks spectral_extend against the symmetry that defines each continuation.
 * The field must sit unchanged at its offset inside the extended grid, an odd axis must vanish on its two wall
 * nodes and satisfy ext[e] = -ext[L - e], an even axis ext[e] = ext[L - 1 - e], and a periodic axis must copy
 * straight through; the axes compose, so a mixed grid is odd in one and even in the other.
 * @param[in] dev [TestDevice&] Device the kernel is compiled and launched on.
 */
void roundTripSpectralExtend( TestDevice& dev ) {
    std::printf( "-- device: spectral_extend (odd / even / periodic reflection) --\n" );
    const int n_c = 5, n_r = 4;
    struct Axes {
        int x, y;
    };
    int index = 0;
    for ( const Axes a : { Axes{ 1, 1 }, Axes{ 2, 2 }, Axes{ 1, 2 }, Axes{ 0, 1 }, Axes{ 2, 0 } } ) {
        const auto length = []( int mode, int n ) { return mode == 1 ? 2 * ( n + 1 ) : ( mode == 2 ? 2 * n : n ); };
        const int ext_c = length( a.x, n_c ), ext_r = length( a.y, n_r ), count = ext_c * ext_r;

        std::vector<C2> field( n_c * n_r );
        for ( int i = 0; i < n_c * n_r; ++i ) field[i] = C2{ 1.0f + 0.5f * float( i ), -2.0f + 0.25f * float( i * i % 7 ) };

        PHOENIX::DSL::EmitConfig cfg;
        cfg.target = dev.target();
        cfg.ceiling = PHOENIX::DSL::PrecisionCeiling::FP32;
        cfg.kind = PHOENIX::DSL::SkeletonKind::Linear;
        cfg.block_size = 256;
        cfg.kernel_name = "spectral_extend";
        cfg.geometry = { count, 1, 0, 0, count };
        cfg.bake_set = { { "ext_c", std::to_string( ext_c ) }, { "n_c", std::to_string( n_c ) }, { "n_r", std::to_string( n_r ) },
                         { "mode_x", std::to_string( a.x ) }, { "mode_y", std::to_string( a.y ) } };
        const PHOENIX::DSL::DslKernel k = PHOENIX::DSL::emitKernel(
            readFile( std::string( PHOENIX_KERNELS_DIR ) + "/spectral_extend.dsl" ), "spectral_extend", cfg );
        std::unique_ptr<TestKernel> ck = dev.compile( k, "s26_spectral_extend_" + std::to_string( index++ ) );

        DeviceBuffer in_dev( dev, field, "extend in" );
        DeviceBuffer out_dev( dev, std::vector<C2>( count, C2{ 9.0f, 9.0f } ), "extend out" );
        OwnedArgVectors owned;
        auto plan = makeLaunchPlan( dev, k, { { "in", in_dev.ptr() }, { "out", out_dev.ptr() } }, 0, {}, owned );
        ck->launch( ( count + 255 ) / 256, plan );
        const std::vector<C2> ext = out_dev.download<C2>( count );

        const auto at = [&]( int r, int c ) { return ext[r * ext_c + c]; };
        const int off_c = a.x == 1 ? 1 : 0, off_r = a.y == 1 ? 1 : 0;
        bool placed = true, symmetric = true;
        for ( int r = 0; r < n_r; ++r )
            for ( int c = 0; c < n_c; ++c )
                placed = placed && sameC2( at( r + off_r, c + off_c ), field[r * n_c + c] );
        for ( int r = 0; r < ext_r; ++r ) {
            for ( int c = 0; c < ext_c; ++c ) {
                const int rc = a.x == 1 ? ( ext_c - c ) % ext_c : ( a.x == 2 ? ext_c - 1 - c : c );
                const int rr = a.y == 1 ? ( ext_r - r ) % ext_r : ( a.y == 2 ? ext_r - 1 - r : r );
                const float sign = ( a.x == 1 ? -1.0f : 1.0f ) * ( a.y == 1 ? -1.0f : 1.0f );
                const C2 here = at( r, c ), mirror = at( rr, rc );
                const bool odd_wall = ( a.x == 1 && ( c == 0 || c == n_c + 1 ) ) || ( a.y == 1 && ( r == 0 || r == n_r + 1 ) );
                if ( odd_wall ) symmetric = symmetric && here.re == 0.0f && here.im == 0.0f;
                else if ( a.x != 0 || a.y != 0 ) symmetric = symmetric && here.re == sign * mirror.re && here.im == sign * mirror.im;
            }
        }
        const std::string tag = "x" + std::to_string( a.x ) + "y" + std::to_string( a.y );
        CHECK( placed, ( "spectral_extend keeps the field at its offset (" + tag + ")" ).c_str() );
        CHECK( symmetric, ( "spectral_extend is odd / even about the walls with zero wall nodes (" + tag + ")" ).c_str() );
    }
}
