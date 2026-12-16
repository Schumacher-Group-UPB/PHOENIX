/**
 * @file parser_fused_tests.cpp
 * @brief Stencil, SSFM, document-kernel and fused-emitter checks, with their device compile and round-trip tests.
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
 * @brief Checks every built-in stencil's cells, weights and error paths.
 */
void unitStencilEmitter() {
    std::printf( "-- unit: built-in stencil emitter --\n" );
    using namespace PHOENIX::DSL;

    {
        const StencilExpansion e =
            expandStencilCalls( "var lap = derivative_stencil_2d_5cell(in_psi, i);" );
        CHECK( e.body.find( "derivative_stencil_2d_5cell" ) == std::string::npos,
               "5cell call replaced" );
        CHECK( e.body.find( "in_psi[i]" ) != std::string::npos, "5cell centre cell" );
        CHECK( e.body.find( "in_psi[i + row_stride]" ) != std::string::npos, "5cell +y cell" );
        CHECK( e.body.find( "in_psi[i - row_stride]" ) != std::string::npos, "5cell -y cell" );
        CHECK( e.body.find( "in_psi[i + 1]" ) != std::string::npos, "5cell +x cell" );
        CHECK( e.body.find( "in_psi[i - 1]" ) != std::string::npos, "5cell -x cell" );
        CHECK( e.body.find( "m2_over_dx2_p_dy2" ) != std::string::npos, "5cell centre scalar" );
        CHECK( e.body.find( "one_over_dy2" ) != std::string::npos, "5cell y weight" );
        CHECK( e.body.find( "one_over_dx2" ) != std::string::npos, "5cell x weight" );
        auto has = [&]( const char* n ) {
            for ( const std::string& s : e.scalars )
                if ( s == n ) return true;
            return false;
        };
        CHECK( has( "m2_over_dx2_p_dy2" ) && has( "one_over_dy2" ) && has( "one_over_dx2" ),
               "5cell scalar list" );
        CHECK( stencilRadius( "derivative_stencil_2d_5cell" ) == 1, "5cell radius" );
    }

    {
        const StencilExpansion e =
            expandStencilCalls( "derivative_stencil_2d_9cell(in_psi, i)" );
        CHECK( e.body.find( "in_psi[i + row_stride + 1]" ) != std::string::npos, "9cell +y+x corner" );
        CHECK( e.body.find( "in_psi[i - row_stride - 1]" ) != std::string::npos, "9cell -y-x corner" );
        CHECK( e.body.find( "in_psi[i + row_stride - 1]" ) != std::string::npos, "9cell +y-x corner" );
        CHECK( e.body.find( "in_psi[i - row_stride + 1]" ) != std::string::npos, "9cell -y+x corner" );
        CHECK( e.body.find( "(5.0)" ) != std::string::npos, "9cell 5/6 weight" );
        CHECK( e.body.find( "12.0" ) != std::string::npos, "9cell 1/12 corner weight" );
        CHECK( stencilRadius( "derivative_stencil_2d_9cell" ) == 1, "9cell radius" );
    }

    {
        const StencilExpansion e =
            expandStencilCalls( "derivative_stencil_2d_9cell_4th(in_psi, i)" );
        CHECK( e.body.find( "in_psi[i + 2]" ) != std::string::npos, "9cell_4th +2x cell" );
        CHECK( e.body.find( "in_psi[i - 2]" ) != std::string::npos, "9cell_4th -2x cell" );
        CHECK( e.body.find( "in_psi[i + 2 * row_stride]" ) != std::string::npos, "9cell_4th +2y cell" );
        CHECK( e.body.find( "in_psi[i - 2 * row_stride]" ) != std::string::npos, "9cell_4th -2y cell" );
        CHECK( e.body.find( "12.0" ) != std::string::npos, "9cell_4th 1/12 weight" );
        CHECK( stencilRadius( "derivative_stencil_2d_9cell_4th" ) == 2, "9cell_4th radius" );
    }

    {
        const StencilExpansion x3 = expandStencilCalls( "derivative_stencil_1d_x_3cell(in_psi, i)" );
        CHECK( x3.body.find( "in_psi[i + 1]" ) != std::string::npos, "1d x 3cell +x" );
        CHECK( x3.body.find( "row_stride" ) == std::string::npos, "1d x 3cell has no row access" );
        const StencilExpansion y3 = expandStencilCalls( "derivative_stencil_1d_y_3cell(in_psi, i)" );
        CHECK( y3.body.find( "in_psi[i + row_stride]" ) != std::string::npos, "1d y 3cell +y" );
        CHECK( y3.body.find( "in_psi[i + 1]" ) == std::string::npos, "1d y 3cell has no column access" );

        const StencilExpansion x5 = expandStencilCalls( "derivative_stencil_1d_x_5cell(in_psi, i)" );
        CHECK( x5.body.find( "in_psi[i + 2]" ) != std::string::npos, "1d x 5cell +2x" );
        const StencilExpansion y5 = expandStencilCalls( "derivative_stencil_1d_y_5cell(in_psi, i)" );
        CHECK( y5.body.find( "in_psi[i + 2 * row_stride]" ) != std::string::npos, "1d y 5cell +2y" );
    }

    {
        const StencilExpansion a = expandStencilCalls( "mixed_derivative_2d_dxdy(in_psi, i)" );
        CHECK( a.body.find( "in_psi[i + row_stride + 1]" ) != std::string::npos, "mix ++" );
        CHECK( a.body.find( "in_psi[i - row_stride - 1]" ) != std::string::npos, "mix --" );
        CHECK( a.body.find( "in_psi[i + row_stride - 1]" ) != std::string::npos, "mix +-" );
        CHECK( a.body.find( "in_psi[i - row_stride + 1]" ) != std::string::npos, "mix -+" );
        CHECK( a.body.find( "4.0 * dx * dy" ) != std::string::npos, "mix normalisation" );
        const StencilExpansion b = expandStencilCalls( "mixed_derivative_2d_dydx(in_psi, i)" );
        CHECK( a.body != b.body, "dxdy and dydx use different groupings" );
        CHECK( stencilRadius( "mixed_derivative_2d_dxdy" ) == 1, "mixed radius" );
    }

    {
        const StencilExpansion e =
            expandStencilCalls( "hamilton_2d(in_psi, i, m_eff_scaled)", "5cell" );
        CHECK( e.body.find( "cmul_scalar(" ) != std::string::npos, "hamilton prefactor multiply" );
        CHECK( e.body.find( "m_eff_scaled" ) != std::string::npos, "hamilton keeps the prefactor" );
    }

    {
        const StencilExpansion a = expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "5cell" );
        const StencilExpansion b = expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "9cell" );
        const StencilExpansion c = expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "9cell4th" );
        CHECK( a.body.find( "i + row_stride + 1" ) == std::string::npos, "generic 5cell has no corners" );
        CHECK( b.body.find( "i + row_stride + 1" ) != std::string::npos, "generic 9cell has corners" );
        CHECK( c.body.find( "i + 2 * row_stride" ) != std::string::npos, "generic 9cell4th reaches radius 2" );
        CHECK( maxStencilRadius( "derivative_stencil_2d(in_psi, i)", "5cell" ) == 1,
               "generic 5cell radius" );
        CHECK( maxStencilRadius( "derivative_stencil_2d(in_psi, i)", "9cell4th" ) == 2,
               "generic 9cell4th radius" );
        CHECK( maxStencilRadius( "derivative_stencil_2d_9cell_4th(in_psi, i)", "5cell" ) == 2,
               "concrete radius ignores the selector" );
        CHECK_THROWS( expandStencilCalls( "derivative_stencil_2d(in_psi, i)", "nope" ), "unknown selector throws" );
    }

    {
        const std::string body =
            "// derivative_stencil_2d_5cell(in_psi, i)\n"
            "var s = \"derivative_stencil_2d_5cell(in_psi, i)\";\n"
            "var lap = derivative_stencil_2d_5cell(in_psi, i);\n";
        const StencilExpansion e = expandStencilCalls( body );
        CHECK( e.body.find( "// derivative_stencil_2d_5cell(in_psi, i)" ) != std::string::npos,
               "stencil comment untouched" );
        CHECK( e.body.find( "\"derivative_stencil_2d_5cell(in_psi, i)\"" ) != std::string::npos,
               "stencil string untouched" );
        CHECK( e.body.find( "var lap = (" ) != std::string::npos, "stencil call expanded" );
    }

    {
        const StencilExpansion e = expandStencilCalls(
            "var lap = derivative_stencil_2d_5cell(\n"
            "    in_psi,\n"
            "    (i + stage_stride)\n"
            ");" );
        CHECK( e.body.find( "in_psi[(i + stage_stride) + row_stride]" ) != std::string::npos,
               "nested index argument kept" );
    }

    CHECK_THROWS( expandStencilCalls( "derivative_stencil_2d_5cell(in_psi)" ), "wrong arity throws" );
    CHECK_THROWS( expandStencilCalls( "derivative_stencil_2d_5cell(x + 1, i)" ), "non-identifier buffer throws" );
    CHECK_THROWS( expandStencilCalls( "hamilton_2d(in_psi, i)" ), "hamilton arity throws" );
    CHECK_THROWS( expandStencilCalls( "mixed_derivative_2d_dxdy(in_psi)" ), "mixed arity throws" );

    CHECK( isStencilFunction( "hamilton_2d" ) && isStencilFunction( "derivative_stencil_2d" ),
           "generic names are stencil functions" );
    CHECK( !isStencilFunction( "cadd" ), "ordinary helper is not a stencil" );
    CHECK( usesStencilFunction( "x = hamilton_2d(in_psi, i, p);" ), "usesStencilFunction true" );
    CHECK( !usesStencilFunction( "x = cadd(a, b);" ), "usesStencilFunction false" );
    CHECK( canonicalHamiltonianStencil( "9cell_4th" ) == "9cell4th", "selector alias canonicalised" );
    CHECK( canonicalHamiltonianStencil( "9cell4th" ) == "9cell4th", "selector canonical" );
}

/**
 * @brief Checks that the halo size follows the stencil radius.
 * A radius-r derivative consumes r rings per stage, so RK4 needs 8,6,4,2 rings for
 * r=2 rather than the 4,3,2,1 of r=1.
 */
void unitStencilHalo() {
    std::printf( "-- unit: stencil halo sizing --\n" );
    const int k = 4;
    auto required_rings = [&]( int radius, int stage ) { return radius * ( k - stage + 1 ); };
    auto launch_rings = [&]( int radius, int stage ) { return k * radius - stage * radius; };

    CHECK( required_rings( 1, 1 ) == 4 && required_rings( 1, 2 ) == 3 &&
               required_rings( 1, 3 ) == 2 && required_rings( 1, 4 ) == 1,
           "radius 1 RK4 needs 4,3,2,1" );
    CHECK( required_rings( 2, 1 ) == 8 && required_rings( 2, 2 ) == 6 &&
               required_rings( 2, 3 ) == 4 && required_rings( 2, 4 ) == 2,
           "radius 2 RK4 needs 8,6,4,2" );
    for ( int r = 1; r <= 2; ++r )
        for ( int s = 1; s <= k; ++s )
            CHECK( launch_rings( r, s ) + r == required_rings( r, s ),
                   "launch halo + radius equals the required input halo" );
    CHECK( launch_rings( 1, 1 ) == 3 && launch_rings( 1, 4 ) == 0, "radius 1 launch chain 3,2,1,0" );
    CHECK( launch_rings( 2, 1 ) == 6 && launch_rings( 2, 4 ) == 0, "radius 2 launch chain 6,4,2,0" );
}

/**
 * @brief Resolves generic stencil names through the system document's selector.
 */
void unitStencilBinding() {
    std::printf( "-- unit: stencil system binding --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;

    const std::string good =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state & output\n"
        "-- Kernel --\n"
        "    out(psi)[i] = derivative_stencil_2d(in(psi), i);\n";
    const SystemParseResult r = parseSystemSource( good, "stencil_good" );
    CHECK( r.ok(), "generic-stencil system parses" );
    if ( !r.ok() ) return;

    const KernelBlock* k = r.document.kernel( KernelKind::Compute );
    CHECK( k != nullptr, "generic-stencil system has a compute block" );
    CHECK( requiredStencilRadius( r.document, "5cell" ) == 1, "5cell needs radius 1" );
    CHECK( requiredStencilRadius( r.document, "9cell4th" ) == 2, "9cell4th needs radius 2" );

    const ScalarCatalog& cat = solverScalarCatalog();
    if ( k ) {
        const DSL::DslSource s5 = dslSourceFromKernelBlock( r.document, *k, cat, "5cell" );
        CHECK( s5.body.find( "derivative_stencil_2d(in_psi" ) == std::string::npos,
               "generic call expanded in the bound body" );
        CHECK( s5.body.find( "i + row_stride + 1" ) == std::string::npos, "5cell binding has no corner" );
        const DSL::DslSource s9 = dslSourceFromKernelBlock( r.document, *k, cat, "9cell4th" );
        CHECK( s9.body.find( "i + 2 * row_stride" ) != std::string::npos,
               "9cell4th binding reaches radius 2" );
        auto hasScalar = [&]( const std::string& n ) {
            for ( const DSL::DeclaredScalar& s : s9.scalars )
                if ( s.name == n ) return true;
            return false;
        };
        CHECK( hasScalar( "one_over_dx2" ) && hasScalar( "one_over_dy2" ),
               "built-in scalars declared by the binding" );
    }

    const std::string bad_ssfm =
        "-- Matrices --\n"
        "psi : complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n"
        "-- Kernel SSFM Linear --\n"
        "    out(psi)[i] = derivative_stencil_2d(in(psi), i);\n";
    CHECK( !parseSystemSource( bad_ssfm, "stencil_bad_ssfm" ).ok(), "stencil in SSFM rejected" );

    const std::string bad_hook =
        "-- Matrices --\n"
        "psi : complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n"
        "-- Summation Hook --\n"
        "    out(psi)[i] = derivative_stencil_2d(in(psi), i);\n";
    CHECK( !parseSystemSource( bad_hook, "stencil_bad_hook" ).ok(), "stencil in summation hook rejected" );
}

/**
 * @brief Checks the derived SSFM nonlinear step and its rejection rules.
 */
void unitSsfmAuto() {
    std::printf( "-- unit: SSFM 'auto' nonlinear block --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    const auto diagnosticSays = []( const SystemParseResult& r, const std::string& needle ) {
        for ( const Diagnostic& d : r.diagnostics )
            if ( d.message.find( needle ) != std::string::npos ) return true;
        return false;
    };
    const auto declaresDt = []( const DSL::DslSource& src ) {
        for ( const DSL::DeclaredScalar& s : src.scalars )
            if ( s.name == "dt" ) return true;
        return false;
    };

    {
        const SystemParseResult r = parseSystemSource( kSystemSource_nlse2d, "nlse2d" );
        CHECK( r.ok(), "nlse2d parses" );
        if ( !r.ok() ) return;
        CHECK( r.document.hasSsfm(), "nlse2d declares the SSFM trio" );
        const MatrixDecl* psi = r.document.matrix( "psi" );
        CHECK( psi && psi->fft, "nlse2d psi carries & fft (SSFM spectrum scratch)" );
        const KernelBlock* block = r.document.kernel( KernelKind::SsfmNonlinear );
        CHECK( block && block->auto_body && block->body.empty(), "nlse2d SSFM nonlinear is 'auto'" );
        if ( block ) {
            const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
            CHECK( src.body.find( "var phx_ssfm_in_psi = in_psi[i];" ) != std::string::npos,
                   "auto captures the component input" );
            CHECK( src.body.find( "cabs2(phx_ssfm_in_psi) > 0.0 ? cdiv(out_psi[i], phx_ssfm_in_psi)" )
                       != std::string::npos,
                   "auto divides the RHS by the field" );
            CHECK( src.body.find( "out_psi[i] = cmul(phx_ssfm_in_psi, cexp(cmul_scalar(phx_ssfm_rate_psi, dt)));" )
                       != std::string::npos,
                   "auto applies the diagonal propagator" );
            CHECK( src.body.find( "in_psi[i + 1]" ) == std::string::npos, "auto drops the x derivative term" );
            CHECK( src.body.find( "in_psi[i - row_stride]" ) == std::string::npos, "auto drops the y derivative term" );
            CHECK( declaresDt( src ), "auto declares dt for the propagation line" );
        }
    }

    {
        const std::string text =
            "-- Matrices --\n"
            "u : complex64 | complex32 & state & fft\n"
            "n : complex64 | complex32 & state\n"
            "-- Kernel --\n"
            "    var wf = in(u)[i];\n"
            "    var rv = in(n)[i];\n"
            "    out(u)[i] = cadd(cmi_conjugate(cmul_scalar(wf, cabs2(wf))), cadd(in(u)[i + 1], in(u)[i - 1]));\n"
            "    out(n)[i] = csub(in(n)[i], cadd(in(n)[i + row_stride], in(n)[i - row_stride]));\n"
            "-- Kernel SSFM Linear --\n"
            "    out(u)[i] = in(u)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "auto\n"
            "-- Kernel SSFM Independent --\n"
            "    out(u)[i] = in(u)[i];\n"
            "    out(n)[i] = in(n)[i];\n";
        const SystemParseResult r = parseSystemSource( text, "auto_twin" );
        CHECK( r.ok(), "synthetic twin system parses" );
        if ( r.ok() ) {
            const KernelBlock* block = r.document.kernel( KernelKind::SsfmNonlinear );
            CHECK( block && block->auto_body, "synthetic twin SSFM nonlinear is 'auto'" );
            if ( block ) {
                const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
                CHECK( src.body.find( "var phx_ssfm_in_u = in_u[i];" ) != std::string::npos,
                       "auto captures the & fft component" );
                CHECK( src.body.find( "cdiv(out_u[i], phx_ssfm_in_u)" ) != std::string::npos,
                       "auto divides the RHS by the field (diagonal propagator)" );
                CHECK( src.body.find( "in_u[i + 1]" ) == std::string::npos
                           && src.body.find( "in_u[i - 1]" ) == std::string::npos,
                       "auto drops hand-written neighbour reads" );
                CHECK( src.body.find( "in_n[i + row_stride]" ) == std::string::npos,
                       "auto drops neighbour reads of a reservoir too" );
                CHECK( src.body.find( "out_n[i] = cadd(phx_ssfm_in_n, cmul_scalar(out_n[i], dt));" )
                           != std::string::npos,
                       "auto Euler-steps the reservoir" );
            }
        }
    }

    {
        const SystemParseResult r = parseSystemSource( kSystemSource_gptetm, "gptetm" );
        CHECK( r.ok(), "gptetm parses" );
        if ( r.ok() ) {
            const KernelBlock* lin = r.document.kernel( KernelKind::SsfmLinear );
            CHECK( lin != nullptr, "gptetm declares the SSFM linear block" );
            if ( lin ) {
                const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *lin, cat );
                CHECK( src.body.find( "cconj(cross)" ) != std::string::npos,
                       "gptetm SSFM linear uses the conjugated cross symbol" );
                CHECK( src.body.find( "cos(angle)" ) != std::string::npos
                           && src.body.find( "sin(angle)" ) != std::string::npos,
                       "gptetm SSFM linear rotates by a real angle" );
                CHECK( src.body.find( "cexp" ) != std::string::npos,
                       "gptetm SSFM linear keeps the kinetic exponential" );
            }
        }
    }

    {
        const std::string compute_auto =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "-- Kernel --\n"
            "auto\n"
            "-- Kernel SSFM Linear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Independent --\n"
            "out(a)[i] = in(a)[i];\n";
        const SystemParseResult r = parseSystemSource( compute_auto, "compute_auto" );
        CHECK( !r.ok() && diagnosticSays( r, "'auto' is only valid" ), "'auto' rejected in -- Kernel --" );

        const std::string independent_auto =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "-- Kernel --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Linear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Independent --\n"
            "auto\n";
        const SystemParseResult r2 = parseSystemSource( independent_auto, "independent_auto" );
        CHECK( !r2.ok() && diagnosticSays( r2, "'auto' is only valid" ), "'auto' rejected in SSFM Independent" );
    }

    {
        const std::string unassigned =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "b : complex32 & state\n"
            "-- Kernel --\n"
            "out(a)[i] = in(a)[i];\n"
            "-- Kernel SSFM Linear --\n"
            "out(a)[i] = in(a)[i];\n"
            "out(b)[i] = in(b)[i];\n"
            "-- Kernel SSFM Nonlinear --\n"
            "auto\n"
            "-- Kernel SSFM Independent --\n"
            "out(a)[i] = in(a)[i];\n"
            "out(b)[i] = in(b)[i];\n";
        const SystemParseResult r = parseSystemSource( unassigned, "unassigned" );
        CHECK( !r.ok() && diagnosticSays( r, "never assigns out(b)" ),
               "'auto' rejected when the compute block skips a state" );
    }
}

/**
 * @brief Binds the embedded system documents to DSL sources and emits them.
 */
void unitDocumentKernel() {
    std::printf( "-- unit: system document kernel binding --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;

    {
        const std::string body =
            "// in(psi) stays\n"
            "var a = in(psi)[i]; /* out(n)[i] */\n"
            "var s = \"in(psi)\";\n"
            "var b = out(psi)[i];\n"
            "var index = in( n )[i];\n";
        const std::string rw = rewriteKernelAccessors( body );
        CHECK( rw.find( "// in(psi) stays" ) != std::string::npos, "accessor rewrite leaves line comments" );
        CHECK( rw.find( "/* out(n)[i] */" ) != std::string::npos, "accessor rewrite leaves block comments" );
        CHECK( rw.find( "\"in(psi)\"" ) != std::string::npos, "accessor rewrite leaves strings" );
        CHECK( rw.find( "var a = in_psi[i];" ) != std::string::npos, "in(psi) rewritten" );
        CHECK( rw.find( "var b = out_psi[i];" ) != std::string::npos, "out(psi) rewritten" );
        CHECK( rw.find( "var index = in_n[i];" ) != std::string::npos, "whitespace in accessor tolerated" );
    }

    const SystemParseResult gp = parseSystemSource( kSystemSource_gpscalar, "gpscalar" );
    const SystemParseResult te = parseSystemSource( kSystemSource_gptetm, "gptetm" );
    const SystemParseResult nlse = parseSystemSource( kSystemSource_nlse2d, "nlse2d" );
    CHECK( gp.ok(), "gpscalar embedded system parses" );
    CHECK( te.ok(), "gptetm embedded system parses" );
    CHECK( nlse.ok(), "nlse2d embedded system parses" );
    if ( !gp.ok() || !te.ok() || !nlse.ok() ) return;

    const ScalarCatalog& cat = solverScalarCatalog();
    const KernelBlock* compute = gp.document.kernel( KernelKind::Compute );
    CHECK( compute != nullptr, "gpscalar has a compute kernel block" );
    if ( compute ) {
        const DSL::DslSource src = dslSourceFromKernelBlock( gp.document, *compute, cat );
        const auto hasMatrix = []( const std::vector<DSL::DeclaredMatrix>& v, const std::string& n ) {
            for ( const DSL::DeclaredMatrix& m : v )
                if ( m.name == n ) return true;
            return false;
        };
        const auto hasScalar = [&]( const std::string& n ) {
            for ( const DSL::DeclaredScalar& s : src.scalars )
                if ( s.name == n ) return true;
            return false;
        };
        CHECK( hasMatrix( src.inputs, "in_psi" ), "compute input in_psi" );
        CHECK( hasMatrix( src.inputs, "in_n" ), "compute input in_n" );
        CHECK( hasMatrix( src.outputs, "out_psi" ), "compute output out_psi" );
        CHECK( hasMatrix( src.inputs, "pump" ), "bare pump matrix" );
        CHECK( hasScalar( "m_eff_scaled" ) && hasScalar( "g_c" ) && hasScalar( "w" ),
               "compute scalars declared from the catalog" );
        CHECK( !hasScalar( "L_x" ), "unreferenced catalog scalars omitted" );

        DSL::EmitConfig cfg;
        cfg.kernel_name = "gpscalar_compute";
        cfg.ceiling = DSL::PrecisionCeiling::FP32;
        cfg.geometry = { 64, 64, 1, 1, 66 };
        cfg.bake_set["w"] = "0.5";
        cfg.flag_defines = { { "PHOENIX_USE_TETM", "0" }, { "PHOENIX_USE_RESERVOIR", "1" },
                             { "PHOENIX_USE_PUMP", "1" }, { "PHOENIX_USE_PULSE", "1" },
                             { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
        const DSL::DslKernel k = DSL::emitKernel( src, cfg );
        CHECK( k.source.find( "StructuredBuffer<complex<float>> in_psi" ) != std::string::npos, "emitted in_psi param" );
        CHECK( k.source.find( "RWStructuredBuffer<complex<float>> out_psi" ) != std::string::npos, "emitted out_psi param" );
        CHECK( k.source.find( "StructuredBuffer<complex<float>> in_n" ) != std::string::npos, "emitted in_n param" );
        CHECK( k.source.find( "StructuredBuffer<float> pump" ) != std::string::npos, "emitted bare pump param" );
        CHECK( k.source.find( "arguments.float32" ) != std::string::npos, "scalars vector-loaded" );
        CHECK( k.source.find( "in_psi[i]" ) != std::string::npos, "accessor body rewritten" );
    }

    if ( const KernelBlock* tc = te.document.kernel( KernelKind::Compute ) ) {
        const DSL::DslSource src = dslSourceFromKernelBlock( te.document, *tc, cat );
        const auto has = []( const std::vector<DSL::DeclaredMatrix>& v, const std::string& n ) {
            for ( const DSL::DeclaredMatrix& m : v )
                if ( m.name == n ) return true;
            return false;
        };
        CHECK( has( src.inputs, "in_psi_plus" ) && has( src.inputs, "in_psi_minus" ), "gptetm twin inputs" );
        CHECK( has( src.outputs, "out_psi_plus" ) && has( src.outputs, "out_psi_minus" ), "gptetm twin outputs" );
        CHECK( has( src.inputs, "pump_plus" ) && has( src.inputs, "pump_minus" ), "gptetm bare twin pump" );
    }

    CHECK( gp.document.hasSsfm() && te.document.hasSsfm() && nlse.document.hasSsfm(),
           "all built-ins declare the three SSFM blocks" );

    CHECK( gp.document.stateMatrices().size() == 2, "gpscalar has two state components" );
    CHECK( te.document.stateMatrices().size() == 4, "gptetm has four state components" );
    {
        const std::string one =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "-- Kernel --\n"
            "    out(a)[i] = in(a)[i];\n";
        const std::string three =
            "-- Matrices --\n"
            "a : complex32 & state\n"
            "b : complex32 & state\n"
            "c : complex32 & state\n"
            "-- Kernel --\n"
            "    out(a)[i] = in(a)[i] + in(b)[i] + in(c)[i];\n"
            "    out(b)[i] = in(b)[i];\n"
            "    out(c)[i] = in(c)[i];\n";
        const SystemParseResult r1 = parseSystemSource( one, "one" );
        const SystemParseResult r3 = parseSystemSource( three, "three" );
        CHECK( r1.ok() && r3.ok(), "1- and 3-component systems parse" );
        if ( r1.ok() && r3.ok() ) {
            CHECK( !r1.document.hasSsfm(), "a system without SSFM blocks reports no SSFM capability" );
            const KernelBlock* k1 = r1.document.kernel( KernelKind::Compute );
            const KernelBlock* k3 = r3.document.kernel( KernelKind::Compute );
            CHECK( k1 && k3, "both synthetic systems have a compute kernel" );
            if ( k1 && k3 ) {
                const DSL::DslSource s1 = dslSourceFromKernelBlock( r1.document, *k1, cat );
                const DSL::DslSource s3 = dslSourceFromKernelBlock( r3.document, *k3, cat );
                const auto has = []( const std::vector<DSL::DeclaredMatrix>& v, const std::string& n ) {
                    for ( const DSL::DeclaredMatrix& m : v )
                        if ( m.name == n ) return true;
                    return false;
                };
                CHECK( r1.document.stateMatrices().size() == 1, "1-component state list" );
                CHECK( r3.document.stateMatrices().size() == 3, "3-component state list" );
                CHECK( has( s1.inputs, "in_a" ) && has( s1.outputs, "out_a" ), "1-component bindings" );
                CHECK( has( s3.inputs, "in_a" ) && has( s3.inputs, "in_b" ) && has( s3.inputs, "in_c" ),
                       "3-component inputs" );
                CHECK( has( s3.outputs, "out_a" ) && has( s3.outputs, "out_b" ) && has( s3.outputs, "out_c" ),
                       "3-component outputs" );
                DSL::EmitConfig c1;
                c1.kernel_name = "one";
                c1.ceiling = DSL::PrecisionCeiling::FP32;
                c1.geometry = { 32, 32, 1, 1, 34 };
                DSL::EmitConfig c3 = c1;
                c3.kernel_name = "three";
                CHECK( DSL::emitKernel( s1, c1 ).source != DSL::emitKernel( s3, c3 ).source,
                       "1- and 3-component emitted sources differ" );
            }
        }
    }

    {
        const std::string bad =
            "-- Matrices --\n"
            "psi : complex32 & state\n"
            "aux : complex32 & auxiliary\n"
            "-- Kernel --\n"
            "    out(aux)[i] = in(psi)[i];\n";
        const SystemParseResult r = parseSystemSource( bad, "bad" );
        CHECK( !r.ok(), "non-state accessor rejected" );
        bool found = false;
        for ( const Diagnostic& d : r.diagnostics )
            if ( d.message.find( "only valid for a state matrix" ) != std::string::npos ) found = true;
        CHECK( found, "non-state accessor diagnostic" );
    }
}

/**
 * @brief Builds a fixed-step explicit RK tableau with @p s stages.
 * @param s Stage count; the coefficients carry no physics, only the emitted shape.
  * @return [PHOENIX::SchemeSpec] The fixed-step scheme with @p s stages.
 */
static PHOENIX::SchemeSpec syntheticFixedScheme( int s ) {
    using namespace PHOENIX;
    SchemeSpec spec;
    spec.tableau.order = 1;
    spec.tableau.c.assign( std::size_t( s ), 0.0 );
    spec.tableau.a.assign( std::size_t( s ) + 1, {} );
    for ( int i = 0; i < s; ++i ) spec.tableau.c[std::size_t( i )] = double( i ) / double( s );
    for ( int st = 2; st <= s; ++st )
        spec.tableau.a[std::size_t( st )].assign( std::size_t( st - 1 ), 1.0 / double( st - 1 ) );
    spec.tableau.b.assign( std::size_t( s ), 1.0 / double( s ) );
    return spec;
}

/**
 * @brief Fused RK4 options (2x2 tile, halo 4, 32x32 subgrid) for an inline or built-in system text.
 * @param text [const std::string&] System source.
 * @param name [const char*] Name the source is parsed under.
 * @param flags [const std::map<std::string, std::string>&] Baked flags; each one also gates the summation hooks.
 * @param ceiling [PHOENIX::DSL::PrecisionCeiling] Run precision ceiling.
 * @param[out] o [PHOENIX::DSL::FusedOptions&] The filled options.
 * @return [bool] False when the source does not parse or has no compute block.
 */
static bool fusedLayoutOptions( const std::string& text, const char* name, const std::map<std::string, std::string>& flags,
                                PHOENIX::DSL::PrecisionCeiling ceiling, PHOENIX::DSL::FusedOptions& o ) {
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const SystemParseResult r = parseSystemSource( text, name );
    if ( !r.ok() ) return false;
    const KernelBlock* block = r.document.kernel( KernelKind::Compute );
    if ( !block ) return false;
    std::map<std::string, int> guards;
    for ( const auto& [flag, value] : flags ) guards[flag] = value == "1" ? 1 : 0;
    o.physics = dslSourceFromKernelBlock( r.document, *block, solverScalarCatalog() );
    o.plan = buildPlan( syntheticFixedScheme( 4 ), false );
    o.flags = flags;
    o.subgrid_N_c = 32;
    o.subgrid_N_r = 32;
    o.halo = 4;
    o.row_offset = 32 + 2 * 4;
    o.tile_c = 2;
    o.tile_r = 2;
    o.ceiling = ceiling;
    for ( int mi : r.document.stateMatrices() ) {
        const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
        DSL::FusedComponent c;
        c.name = m.name;
        c.types = m.types;
        applySummationHook( r.document, solverScalarCatalog(), guards, m.name, c.hook );
        o.components.push_back( std::move( c ) );
    }
    return true;
}

/**
 * @brief Emits the full fused kernel for @p f under the geometry fusedLayoutOptions() sets up.
 * @param f [const PHOENIX::DSL::FusedSpec&] Fused source and geometry.
 * @param o [const PHOENIX::DSL::FusedOptions&] The options @p f was emitted from.
 * @param target [PHOENIX::DSL::DslTarget] Compile target.
 * @param kernel_name [const std::string&] Entry-point name.
 * @return [PHOENIX::DSL::DslKernel] The emitted kernel.
 */
static PHOENIX::DSL::DslKernel fusedLayoutKernel( const PHOENIX::DSL::FusedSpec& f, const PHOENIX::DSL::FusedOptions& o,
                                                  PHOENIX::DSL::DslTarget target, const std::string& kernel_name ) {
    using namespace PHOENIX;
    DSL::EmitConfig cfg;
    cfg.target = target;
    cfg.kernel_name = kernel_name;
    cfg.ceiling = o.ceiling;
    cfg.geometry = { 32, 32, o.halo, 0, 32 + 2 * o.halo };
    cfg.kind = DSL::SkeletonKind::Fused;
    cfg.fused_tile_c = f.geometry.tile_c;
    cfg.fused_tile_r = f.geometry.tile_r;
    cfg.fused_blocks_c = f.geometry.blocks_c;
    cfg.fused_blocks_r = f.geometry.blocks_r;
    cfg.fused_stages = f.geometry.stages;
    cfg.flag_defines = o.flags;
    return DSL::emitKernel( f.source, cfg );
}

/**
 * @brief Whether @p f declares a groupshared tile named @p name.
 * @param f [const PHOENIX::DSL::FusedSpec&] Fused source.
 * @param name [const std::string&] Tile name, e.g. `cur_n`.
 * @return [bool] True when the source's shared declarations contain @p name.
 */
static bool hasSharedTile( const PHOENIX::DSL::FusedSpec& f, const std::string& name ) {
    for ( const auto& s : f.source.shared )
        if ( s.name == name ) return true;
    return false;
}

/**
 * @brief A two-component system: psi is stencil-read, the reservoir n either stencil-read or touched only at `i`.
 * @param stencil [bool] Whether n's update reads its right neighbour.
 * @param n_types [const char*] n's declared type union.
 * @return [std::string] The system source.
 */
static std::string reservoirSystem( bool stencil, const char* n_types ) {
    return std::string( "-- Matrices --\n"
                        "psi : complex64 | complex32 & state & output\n"
                        "n   : " ) + n_types + " & state & output\n"
           "-- Kernel --\n"
           "    out(psi)[i] = cadd(hamilton_2d(in(psi), i, 1.0), in(n)[i]);\n"
           + ( stencil ? "    out(n)[i] = csub(in(n)[i + 1], in(n)[i]);\n" : "    out(n)[ i ] = cneg(in(n)[i]);\n" );
}

/**
 * @brief Checks the fused emitter's tiled / point-local component layout and its shared-memory accounting.
 */
static void unitFusedLayout() {
    using namespace PHOENIX;
    const std::map<std::string, std::string> on = {
        { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" }, { "PHOENIX_USE_PULSE", "1" },
        { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
    const long long elems = ( 2 + 2 * 4 ) * ( 2 + 2 * 4 );
    try {
        DSL::FusedOptions o;
        CHECK( fusedLayoutOptions( kSystemSource_gpscalar, "gpscalar", on, DSL::PrecisionCeiling::FP32, o ),
               "layout: gpscalar parses" );
        const DSL::FusedSpec f = DSL::emitFusedSource( o );
        CHECK( hasSharedTile( f, "cur_psi" ) && hasSharedTile( f, "k4_psi" ), "layout: gpscalar psi is tiled" );
        CHECK( !hasSharedTile( f, "cur_n" ) && !hasSharedTile( f, "x_n" ) && !hasSharedTile( f, "k1_n" ),
               "layout: gpscalar n has no groupshared tile" );
        CHECK( f.source.body.find( "complex<float> k4_n[PHOENIX_FUSED_CPT];" ) != std::string::npos,
               "layout: gpscalar n lives in per-thread arrays" );
        CHECK( f.source.body.find( "x_n[phx_j]" ) != std::string::npos, "layout: gpscalar n indexed by phx_j" );
        CHECK( f.source.body.find( "_n[phx_li" ) == std::string::npos, "layout: gpscalar n never tile-indexed" );
        CHECK( f.geometry.shared_bytes == 6 * elems * 8, "layout: gpscalar shared bytes count psi only" );

        const DSL::DslKernel k = fusedLayoutKernel( f, o, DSL::DslTarget::CUDA, "fused_layout_gpscalar" );
        CHECK( k.source.find( "#define PHOENIX_FUSED_CPT 1\n" ) != std::string::npos,
               "layout: PHOENIX_FUSED_CPT = ceil(100 / 256)" );
        CHECK( k.source.find( "groupshared complex<float> cur_n" ) == std::string::npos,
               "layout: gpscalar kernel declares no n tile" );
    } catch ( const std::exception& e ) {
        CHECK( false, ( std::string( "layout: gpscalar: " ) + e.what() ).c_str() );
    }
    try {
        std::map<std::string, std::string> off = on;
        off["PHOENIX_USE_RESERVOIR"] = "0";
        DSL::FusedOptions o;
        CHECK( fusedLayoutOptions( kSystemSource_gpscalar, "gpscalar", off, DSL::PrecisionCeiling::FP32, o ),
               "layout: gpscalar parses (reservoir off)" );
        const DSL::FusedSpec f = DSL::emitFusedSource( o );
        bool has_out_n = false;
        for ( const auto& m : f.source.outputs ) has_out_n = has_out_n || m.name == "out_n";
        CHECK( !has_out_n && f.source.body.find( "x_n" ) == std::string::npos, "layout: reservoir off leaves n inactive" );
        CHECK( f.geometry.shared_bytes == 6 * elems * 8, "layout: reservoir off shared bytes" );
    } catch ( const std::exception& e ) {
        CHECK( false, ( std::string( "layout: reservoir off: " ) + e.what() ).c_str() );
    }
    try {
        DSL::FusedOptions o;
        CHECK( fusedLayoutOptions( reservoirSystem( true, "complex64 | complex32" ), "stencil_n", on,
                                   DSL::PrecisionCeiling::FP32, o ),
               "layout: stencil-read reservoir parses" );
        const DSL::FusedSpec f = DSL::emitFusedSource( o );
        CHECK( hasSharedTile( f, "cur_n" ) && hasSharedTile( f, "k4_n" ), "layout: stencil-read n is tiled" );
        CHECK( f.source.body.find( "phx_j]" ) == std::string::npos, "layout: no per-thread arrays when every component is tiled" );
        CHECK( f.geometry.shared_bytes == 6 * elems * ( 8 + 8 ), "layout: two fp32 tiles" );
    } catch ( const std::exception& e ) {
        CHECK( false, ( std::string( "layout: stencil-read n: " ) + e.what() ).c_str() );
    }
    try {
        DSL::FusedOptions o;
        CHECK( fusedLayoutOptions( reservoirSystem( true, "complex64" ), "stencil_n_wide", on,
                                   DSL::PrecisionCeiling::FP32, o ),
               "layout: fp64-only stencil-read reservoir parses" );
        CHECK( DSL::emitFusedSource( o ).geometry.shared_bytes == 6 * elems * ( 8 + 16 ),
               "layout: mixed-size tiles sum their own element sizes" );
    } catch ( const std::exception& e ) {
        CHECK( false, ( std::string( "layout: mixed-size tiles: " ) + e.what() ).c_str() );
    }
    try {
        DSL::FusedOptions o;
        CHECK( fusedLayoutOptions( reservoirSystem( false, "complex64" ), "point_n_wide", on,
                                   DSL::PrecisionCeiling::FP32, o ),
               "layout: fp64-only point-local reservoir parses" );
        const DSL::FusedSpec f = DSL::emitFusedSource( o );
        CHECK( !hasSharedTile( f, "cur_n" ), "layout: point-local n is untiled" );
        CHECK( f.source.body.find( "complex<double> cur_n[PHOENIX_FUSED_CPT];" ) != std::string::npos,
               "layout: point-local n keeps its own element type" );
        CHECK( f.geometry.shared_bytes == 6 * elems * 8, "layout: point-local n adds no shared bytes" );
    } catch ( const std::exception& e ) {
        CHECK( false, ( std::string( "layout: point-local n: " ) + e.what() ).c_str() );
    }
}

/**
 * @brief Checks the fused RK emitter's tiles, index model and geometry.
 */
void unitFusedEmitter() {
    std::printf( "-- unit: fused RK emitter --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    struct Sys { const char* name; const char* text; };
    const Sys systems[] = {
        { "gpscalar", kSystemSource_gpscalar },
        { "gptetm", kSystemSource_gptetm },
        { "nlse2d", kSystemSource_nlse2d },
    };
    const std::map<std::string, std::string> flags = {
        { "PHOENIX_USE_TETM", "1" }, { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" },
        { "PHOENIX_USE_PULSE", "1" }, { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
    const std::map<std::string, int> guards = {
        { "PHOENIX_USE_TETM", 1 }, { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_PUMP", 1 },
        { "PHOENIX_USE_PULSE", 1 }, { "PHOENIX_USE_POTENTIAL", 1 }, { "PHOENIX_USE_STOCHASTIC", 1 } };
    const int stage_counts[] = { 2, 3, 4, 6, 13 };

    for ( const Sys& sys : systems ) {
        const SystemParseResult r = parseSystemSource( sys.text, sys.name );
        CHECK( r.ok(), ( std::string( sys.name ) + " parses for the fused emitter" ).c_str() );
        if ( !r.ok() ) continue;
        const KernelBlock* block = r.document.kernel( KernelKind::Compute );
        CHECK( block != nullptr, ( std::string( sys.name ) + " has a compute block" ).c_str() );
        if ( !block ) continue;
        const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat );

        for ( int s : stage_counts ) {
            const SchemeSpec spec = syntheticFixedScheme( s );
            const int halo = spec.maxStage();

            DSL::FusedOptions o;
            o.physics = physics;
            o.plan = buildPlan( spec, false );
            o.flags = flags;
            o.subgrid_N_c = 32;
            o.subgrid_N_r = 32;
            o.halo = halo;
            o.row_offset = 32 + 2 * halo;
            o.tile_c = 2;
            o.tile_r = 2;
            o.ceiling = DSL::PrecisionCeiling::FP32;
            for ( int mi : r.document.stateMatrices() ) {
                const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                DSL::FusedComponent c;
                c.name = m.name;
                c.types = m.types;
                applySummationHook( r.document, cat, guards, m.name, c.hook );
                o.components.push_back( std::move( c ) );
            }

            const std::string label = std::string( sys.name ) + " S" + std::to_string( s );
            try {
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( !f.source.body.empty(), ( label + " emits a body" ).c_str() );
                CHECK( f.geometry.stages == s, ( label + " stage count" ).c_str() );
                CHECK( f.geometry.tw == 2 + 2 * halo && f.geometry.th == 2 + 2 * halo,
                       ( label + " tile extent" ).c_str() );
                CHECK( f.source.body.find( "cur_" ) != std::string::npos, ( label + " has cur tiles" ).c_str() );
                CHECK( f.source.body.find( "phx_li" ) != std::string::npos, ( label + " uses the tile-local index" ).c_str() );
                CHECK( f.source.body.find( "k1_" ) != std::string::npos, ( label + " has K tiles" ).c_str() );

                DSL::EmitConfig cfg;
                cfg.kernel_name = "fused_" + std::string( sys.name ) + "_" + std::to_string( s );
                cfg.ceiling = DSL::PrecisionCeiling::FP32;
                cfg.geometry = { 32, 32, halo, 0, 32 + 2 * halo };
                cfg.kind = DSL::SkeletonKind::Fused;
                cfg.fused_tile_c = f.geometry.tile_c;
                cfg.fused_tile_r = f.geometry.tile_r;
                cfg.fused_blocks_c = f.geometry.blocks_c;
                cfg.fused_blocks_r = f.geometry.blocks_r;
                cfg.fused_stages = f.geometry.stages;
                cfg.flag_defines = flags;
                const DSL::DslKernel k = DSL::emitKernel( f.source, cfg );
                CHECK( k.source.find( "PHOENIX_FUSED_TW " ) != std::string::npos,
                       ( label + " emits PHOENIX_FUSED_TW" ).c_str() );
                CHECK( k.source.find( "groupshared complex<float> cur_" ) != std::string::npos,
                       ( label + " emits groupshared cur tiles" ).c_str() );
                CHECK( k.source.find( "arguments.float32" ) != std::string::npos,
                       ( label + " vector-loads dt" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( label + ": " + e.what() ).c_str() );
            }
        }

        {
            SchemeSpec a = syntheticFixedScheme( 4 );
            a.adaptive = true;
            a.shape = EmbeddedShape::NoExtraStage;
            a.tableau.b_hat = a.tableau.b;
            DSL::FusedOptions o;
            o.physics = physics;
            o.plan = buildPlan( a, true );
            o.flags = flags;
            o.subgrid_N_c = 32;
            o.subgrid_N_r = 32;
            o.halo = a.maxStage();
            o.row_offset = 32 + 2 * o.halo;
            o.tile_c = 2;
            o.tile_r = 2;
            CHECK_THROWS( DSL::emitFusedSource( o ),
                          ( std::string( sys.name ) + " adaptive fused plan rejected" ).c_str() );
        }
    }
    {
        const std::string src_text =
            "-- Matrices --\n"
            "psi : complex64 | complex32 & state & output\n"
            "-- Kernel --\n"
            "    out(psi)[i] = derivative_stencil_2d_9cell_4th(in(psi), i);\n";
        const SystemParseResult r = parseSystemSource( src_text, "stencil_r2_fused" );
        CHECK( r.ok(), "radius-2 fused system parses" );
        if ( r.ok() ) {
            const KernelBlock* block = r.document.kernel( KernelKind::Compute );
            CHECK( block != nullptr, "radius-2 fused system has a compute block" );
            if ( block ) {
                const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat, "5cell" );
                const SchemeSpec spec = syntheticFixedScheme( 4 );
                DSL::FusedOptions o;
                o.physics = physics;
                o.plan = buildPlan( spec, false );
                o.flags = flags;
                o.subgrid_N_c = 32;
                o.subgrid_N_r = 32;
                o.halo = 8; ///< stages * radius for RK4 at radius 2
                o.row_offset = 32 + 2 * 8;
                o.tile_c = 2;
                o.tile_r = 2;
                o.stencil_radius = 2;
                o.ceiling = DSL::PrecisionCeiling::FP32;
                for ( int mi : r.document.stateMatrices() ) {
                    const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                    DSL::FusedComponent c;
                    c.name = m.name;
                    c.types = m.types;
                    o.components.push_back( std::move( c ) );
                }
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( f.geometry.stencil_radius == 2, "radius-2 fused geometry records the radius" );
                CHECK( f.geometry.tw == 2 + 2 * 8, "radius-2 fused tile halo" );
                CHECK( f.source.body.find( "phx_sy >= 2" ) != std::string::npos, "K1 shrink = r" );
                CHECK( f.source.body.find( "phx_sy >= 4" ) != std::string::npos, "K2 shrink = 2r" );
                CHECK( f.source.body.find( "phx_sy >= 6" ) != std::string::npos, "K3 shrink = 3r" );
                CHECK( f.source.body.find( "phx_sy >= 8" ) != std::string::npos, "K4/final shrink = Sr" );
                o.halo = 7;
                o.row_offset = 32 + 2 * 7;
                CHECK_THROWS( DSL::emitFusedSource( o ), "radius-2 fused requires halo >= S*r" );
            }
        }
    }
    unitFusedLayout();
}

/**
 * @brief Emits and compiles every document kernel family for the built-in systems.
 * This is the per-family compile gate with every feature flag on, so a body or
 * accessor-resolution change fails here rather than at run time.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void compileDocumentKernels( TestDevice& dev ) {
    std::printf( "-- device: system-document kernel emit + compile --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    struct SystemFixture {
        const char* name;
        const char* text;
    };
    const SystemFixture systems[] = {
        { "gpscalar", kSystemSource_gpscalar },
        { "gptetm", kSystemSource_gptetm },
        { "nlse2d", kSystemSource_nlse2d },
    };
    const KernelKind kinds[] = { KernelKind::Compute, KernelKind::SsfmLinear,
                                 KernelKind::SsfmNonlinear, KernelKind::SsfmIndependent };
    const char* kind_names[] = { "compute", "ssfm_linear", "ssfm_nonlinear", "ssfm_independent" };

    for ( const SystemFixture& sys : systems ) {
        const SystemParseResult r = parseSystemSource( sys.text, sys.name );
        CHECK( r.ok(), ( std::string( sys.name ) + " parses" ).c_str() );
        if ( !r.ok() ) continue;
        for ( int ki = 0; ki < 4; ++ki ) {
            const KernelBlock* block = r.document.kernel( kinds[ki] );
            if ( !block ) continue;
            const DSL::DslSource src = dslSourceFromKernelBlock( r.document, *block, cat );
            const bool ssfm = ( kinds[ki] != KernelKind::Compute );
            const DSL::PrecisionCeiling ceilings[] = { DSL::PrecisionCeiling::FP32,
                                                       DSL::PrecisionCeiling::FP64 };
            for ( const DSL::PrecisionCeiling ceiling : ceilings ) {
                DSL::EmitConfig cfg;
                cfg.target = dev.target();
                cfg.kernel_name = std::string( sys.name ) + "_" + kind_names[ki];
                cfg.ceiling = ceiling;
                cfg.geometry = ssfm ? PHOENIX::DSL::GridGeometry{ 96, 96, 0, 0, 96 }
                                    : PHOENIX::DSL::GridGeometry{ 96, 96, 1, 1, 98 };
                cfg.bake_set["w"] = "0.5";
                cfg.flag_defines = { { "PHOENIX_USE_TETM", "1" }, { "PHOENIX_USE_RESERVOIR", "1" },
                                     { "PHOENIX_USE_PUMP", "1" }, { "PHOENIX_USE_PULSE", "1" },
                                     { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
                const std::string precision =
                    ceiling == DSL::PrecisionCeiling::FP64 ? " fp64" : " fp32";
                const std::string label = std::string( "doc " ) + sys.name + " " + kind_names[ki] + precision;
                try {
                    const DSL::DslKernel k = DSL::emitKernel( src, cfg );
                    (void)dev.compile( k, "doc_" + std::string( sys.name ) + "_" + kind_names[ki] + precision );
                    CHECK( true, ( label + " emits + compiles" ).c_str() );
                } catch ( const std::exception& e ) {
                    CHECK( false, ( label + ": " + e.what() ).c_str() );
                }
            }
        }

        const std::map<std::string, int> combos[] = {
            { { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_STOCHASTIC", 1 } },
            { { "PHOENIX_USE_RESERVOIR", 0 }, { "PHOENIX_USE_STOCHASTIC", 1 } },
            { { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_STOCHASTIC", 0 } },
        };
        for ( int ci : r.document.stateMatrices() ) {
            const MatrixDecl& m = r.document.matrices[(std::size_t)ci];
            if ( m.name == "n" || m.name.rfind( "n_", 0 ) == 0 ) continue;
            int combo = 0;
            for ( const auto& guards : combos ) {
                DSL::SummationOptions opts;
                opts.weights = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
                opts.mode = DSL::SummationMode::SumToInput;
                opts.elements_per_thread = DSL::kSummationElementsPerThread;
                applySummationHook( r.document, cat, guards, m.name, opts );
                DSL::EmitConfig cfg;
                cfg.target = dev.target();
                cfg.kernel_name = "doc_" + std::string( sys.name ) + "_sum_hook_" + std::to_string( combo );
                cfg.ceiling = DSL::PrecisionCeiling::FP32;
                cfg.geometry = { 96, 96, 1, 1, 98 };
                cfg.elements_per_thread = opts.elements_per_thread;
                cfg.bake_set = DSL::emitSummationSource( opts ).baked_weights;
                for ( const auto& [g, v] : guards ) cfg.flag_defines[g] = v ? "1" : "0";
                const std::string label = std::string( "doc " ) + sys.name + " sum hook " + m.name
                                        + " combo" + std::to_string( combo );
                try {
                    const DSL::DslKernel k = DSL::emitKernel( DSL::emitSummationSource( opts ).source, cfg );
                    (void)dev.compile( k, "doc_" + std::string( sys.name ) + "_sumhook_"
                                                     + m.name + "_" + std::to_string( combo ) );
                    CHECK( true, ( label + " emits + compiles" ).c_str() );
                } catch ( const std::exception& e ) {
                    CHECK( false, ( label + ": " + e.what() ).c_str() );
                }
                ++combo;
            }
        }
    }
}
/**
 * @brief Emits and compiles the fused-RK kernel for every supported stage count.
 * An oversized scheme (13 stages) must report the shared-memory fallback instead of
 * emitting an unbuildable kernel.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void compileFusedKernels( TestDevice& dev ) {
    std::printf( "-- device: fused-RK kernel emit + compile --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;
    const ScalarCatalog& cat = solverScalarCatalog();

    struct Sys { const char* name; const char* text; };
    const Sys systems[] = {
        { "gpscalar", kSystemSource_gpscalar },
        { "gptetm", kSystemSource_gptetm },
        { "nlse2d", kSystemSource_nlse2d },
    };
    const std::map<std::string, std::string> flags = {
        { "PHOENIX_USE_TETM", "1" }, { "PHOENIX_USE_RESERVOIR", "1" }, { "PHOENIX_USE_PUMP", "1" },
        { "PHOENIX_USE_PULSE", "1" }, { "PHOENIX_USE_POTENTIAL", "1" }, { "PHOENIX_USE_STOCHASTIC", "1" } };
    const std::map<std::string, int> guards = {
        { "PHOENIX_USE_TETM", 1 }, { "PHOENIX_USE_RESERVOIR", 1 }, { "PHOENIX_USE_PUMP", 1 },
        { "PHOENIX_USE_PULSE", 1 }, { "PHOENIX_USE_POTENTIAL", 1 }, { "PHOENIX_USE_STOCHASTIC", 1 } };

    for ( const Sys& sys : systems ) {
        const SystemParseResult r = parseSystemSource( sys.text, sys.name );
        if ( !r.ok() ) { CHECK( false, ( std::string( sys.name ) + " parses" ).c_str() ); continue; }
        const KernelBlock* block = r.document.kernel( KernelKind::Compute );
        if ( !block ) { CHECK( false, ( std::string( sys.name ) + " compute block" ).c_str() ); continue; }
        const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat );

        const auto buildOpts = [&]( int s, int tile, DSL::FusedOptions& o ) {
            const SchemeSpec spec = syntheticFixedScheme( s );
            o.physics = physics;
            o.plan = buildPlan( spec, false );
            o.flags = flags;
            o.subgrid_N_c = 32;
            o.subgrid_N_r = 32;
            o.halo = spec.maxStage();
            o.row_offset = 32 + 2 * o.halo;
            o.tile_c = tile;
            o.tile_r = tile;
            o.ceiling = DSL::PrecisionCeiling::FP32;
            for ( int mi : r.document.stateMatrices() ) {
                const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                DSL::FusedComponent c;
                c.name = m.name;
                c.types = m.types;
                applySummationHook( r.document, cat, guards, m.name, c.hook );
                o.components.push_back( std::move( c ) );
            }
        };

        for ( int s : { 2, 3, 4, 6 } ) {
            DSL::FusedOptions o;
            buildOpts( s, 1, o );
            const std::string label = std::string( "fused " ) + sys.name + " S" + std::to_string( s );
            try {
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( f.geometry.fits, ( label + " fits the shared budget" ).c_str() );
                DSL::EmitConfig cfg;
                cfg.target = dev.target();
                cfg.kernel_name = "fused_" + std::string( sys.name ) + "_" + std::to_string( s );
                cfg.ceiling = DSL::PrecisionCeiling::FP32;
                cfg.geometry = { 32, 32, o.halo, 0, 32 + 2 * o.halo };
                cfg.kind = DSL::SkeletonKind::Fused;
                cfg.fused_tile_c = f.geometry.tile_c;
                cfg.fused_tile_r = f.geometry.tile_r;
                cfg.fused_blocks_c = f.geometry.blocks_c;
                cfg.fused_blocks_r = f.geometry.blocks_r;
                cfg.fused_stages = f.geometry.stages;
                cfg.flag_defines = flags;
                const DSL::DslKernel k = DSL::emitKernel( f.source, cfg );
                (void)dev.compile( k, cfg.kernel_name );
                CHECK( true, ( label + " emits + compiles" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( label + ": " + e.what() ).c_str() );
            }
        }

        {
            DSL::FusedOptions o;
            buildOpts( 13, 2, o );
            try {
                const DSL::FusedSpec f = DSL::emitFusedSource( o );
                CHECK( !f.geometry.fits, ( std::string( "fused " ) + sys.name
                                          + " S13 reports the fallback" ).c_str() );
            } catch ( const std::exception& e ) {
                CHECK( false, ( std::string( "fused " ) + sys.name + " S13: " + e.what() ).c_str() );
            }
        }
    }

    {
        const std::string text =
            "-- Matrices --\n"
            "psi : complex64 | complex32 & state & output\n"
            "-- Kernel --\n"
            "    out(psi)[i] = derivative_stencil_2d_9cell_4th(in(psi), i);\n";
        const SystemParseResult r = parseSystemSource( text, "stencil_r2_fused_dev" );
        CHECK( r.ok(), "radius-2 fused device system parses" );
        if ( r.ok() ) {
            const KernelBlock* block = r.document.kernel( KernelKind::Compute );
            CHECK( block != nullptr, "radius-2 fused device compute block" );
            if ( block ) {
                const DSL::DslSource physics = dslSourceFromKernelBlock( r.document, *block, cat );
                const SchemeSpec spec = syntheticFixedScheme( 4 );
                DSL::FusedOptions o;
                o.physics = physics;
                o.plan = buildPlan( spec, false );
                o.flags = flags;
                o.subgrid_N_c = 32;
                o.subgrid_N_r = 32;
                o.halo = 8;
                o.row_offset = 32 + 2 * 8;
                o.tile_c = 2;
                o.tile_r = 2;
                o.stencil_radius = 2;
                o.ceiling = DSL::PrecisionCeiling::FP32;
                for ( int mi : r.document.stateMatrices() ) {
                    const MatrixDecl& m = r.document.matrices[std::size_t( mi )];
                    DSL::FusedComponent c;
                    c.name = m.name;
                    c.types = m.types;
                    o.components.push_back( std::move( c ) );
                }
                try {
                    const DSL::FusedSpec f = DSL::emitFusedSource( o );
                    DSL::EmitConfig cfg;
                    cfg.target = dev.target();
                    cfg.kernel_name = "fused_stencil_r2_dev";
                    cfg.ceiling = DSL::PrecisionCeiling::FP32;
                    cfg.geometry = { 32, 32, 8, 0, 32 + 2 * 8 };
                    cfg.kind = DSL::SkeletonKind::Fused;
                    cfg.fused_tile_c = f.geometry.tile_c;
                    cfg.fused_tile_r = f.geometry.tile_r;
                    cfg.fused_blocks_c = f.geometry.blocks_c;
                    cfg.fused_blocks_r = f.geometry.blocks_r;
                    cfg.fused_stages = f.geometry.stages;
                    cfg.flag_defines = flags;
                    const DSL::DslKernel k = DSL::emitKernel( f.source, cfg );
                    (void)dev.compile( k, "fused_stencil_r2_dev" );
                    CHECK( true, "radius-2 fused stencil emits + compiles" );
                } catch ( const std::exception& e ) {
                    CHECK( false, ( std::string( "radius-2 fused stencil: " ) + e.what() ).c_str() );
                }
            }
        }
    }

    struct Layout { const char* name; std::string text; DSL::PrecisionCeiling ceiling; };
    const Layout layouts[] = {
        { "gpscalar_fp64", kSystemSource_gpscalar, DSL::PrecisionCeiling::FP64 },
        { "stencil_n", reservoirSystem( true, "complex64 | complex32" ), DSL::PrecisionCeiling::FP32 },
        { "point_n", reservoirSystem( false, "complex64 | complex32" ), DSL::PrecisionCeiling::FP32 },
        { "point_n_fp64", reservoirSystem( false, "complex64 | complex32" ), DSL::PrecisionCeiling::FP64 },
    };
    for ( const Layout& l : layouts ) {
        const std::string label = std::string( "fused layout " ) + l.name;
        try {
            DSL::FusedOptions o;
            if ( !fusedLayoutOptions( l.text, l.name, flags, l.ceiling, o ) ) {
                CHECK( false, ( label + " parses" ).c_str() );
                continue;
            }
            o.tile_c = o.tile_r = 8;
            const DSL::FusedSpec f = DSL::emitFusedSource( o );
            (void)dev.compile( fusedLayoutKernel( f, o, dev.target(), "fused_layout_" + std::string( l.name ) ),
                               "fused_layout_" + std::string( l.name ) );
            CHECK( true, ( label + " emits + compiles" ).c_str() );
        } catch ( const std::exception& e ) {
            CHECK( false, ( label + ": " + e.what() ).c_str() );
        }
    }
}

/**
 * @brief Compares every built-in stencil with the analytic derivative of a polynomial.
 * The polynomial is continued into the halo, so border cells only match when the
 * kernel reads the correct halo cells. Baked fp64 constants carry the @c lf suffix
 * because Slang's default float literal is fp32.
 * @param[in] dev [TestDevice&] Device the kernels are compiled and launched on.
 */
void roundTripStencils( TestDevice& dev ) {
    std::printf( "-- device: built-in stencil cell/halo round-trip --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::System;

    auto dbl = []( double v ) {
        std::ostringstream os;
        os.precision( 17 );
        os << v;
        std::string s = os.str();
        if ( s.find( '.' ) == std::string::npos && s.find( 'e' ) == std::string::npos
             && s.find( 'E' ) == std::string::npos )
            s += ".0";
        s += "lf";
        return s;
    };

    enum class Field { Quadratic, Quartic, MixedProduct };
    struct Case {
        const char* name;
        const char* call;
        const char* selector;
        int radius;
        int order;      ///< 2 when a quadratic field is exact, 4 when a quartic is
        Field field;
    };
    const Case cases[] = {
        { "2d_5cell", "derivative_stencil_2d_5cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "2d_9cell", "derivative_stencil_2d_9cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "2d_9cell_4th", "derivative_stencil_2d_9cell_4th(in(psi), i)", "5cell", 2, 4, Field::Quartic },
        { "1d_x_3cell", "derivative_stencil_1d_x_3cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "1d_x_5cell", "derivative_stencil_1d_x_5cell(in(psi), i)", "5cell", 2, 4, Field::Quartic },
        { "1d_y_3cell", "derivative_stencil_1d_y_3cell(in(psi), i)", "5cell", 1, 2, Field::Quadratic },
        { "1d_y_5cell", "derivative_stencil_1d_y_5cell(in(psi), i)", "5cell", 2, 4, Field::Quartic },
        { "mixed_dxdy", "mixed_derivative_2d_dxdy(in(psi), i)", "5cell", 1, 2, Field::MixedProduct },
        { "mixed_dydx", "mixed_derivative_2d_dydx(in(psi), i)", "5cell", 1, 2, Field::MixedProduct },
        { "hamilton_2d_5cell", "hamilton_2d(in(psi), i, pref)", "5cell", 1, 2, Field::Quadratic },
        { "hamilton_2d_9cell_4th", "hamilton_2d(in(psi), i, pref)", "9cell4th", 2, 4, Field::Quartic },
    };

    const int n = 8;
    const double dx = 0.7;
    const double dy = 0.4;
    const double A = 1.0 / ( dx * dx );
    const double B = 1.0 / ( dy * dy );
    const double pref = 2.5;
    const double tol = 1e-9;

    for ( const Case& c : cases ) {
        const std::string source =
            "-- Parameters --\n"
            "pref : float64 | float32 = 2.5\n"
            "-- Matrices --\n"
            "psi : complex64 | complex32 & state & output\n"
            "-- Kernel --\n"
            "    out(psi)[i] = " + std::string( c.call ) + ";\n";
        const SystemParseResult r = parseSystemSource( source, std::string( "stencil_" ) + c.name );
        CHECK( r.ok(), ( std::string( "stencil " ) + c.name + " system parses" ).c_str() );
        if ( !r.ok() ) continue;
        const KernelBlock* block = r.document.kernel( KernelKind::Compute );
        CHECK( block != nullptr, ( std::string( "stencil " ) + c.name + " has a compute block" ).c_str() );
        if ( !block ) continue;

        const DSL::DslSource src = dslSourceFromKernelBlock(
            r.document, *block, solverScalarCatalog(), c.selector );
        CHECK( src.body.find( "derivative_stencil" ) == std::string::npos
                   && src.body.find( "hamilton_2d" ) == std::string::npos,
               ( std::string( "stencil " ) + c.name + " call expanded" ).c_str() );

        const int H = 3 * c.radius;
        const int row_offset = n + 2 * H;
        const size_t padded = size_t( row_offset ) * row_offset;
        for ( int stage = 1; stage <= 3; ++stage ) {
            const int ch = H - stage * c.radius;

            DSL::EmitConfig cfg;
            cfg.target = dev.target();
            cfg.kernel_name = std::string( "stencil_" ) + c.name + "_s" + std::to_string( stage );
            cfg.ceiling = DSL::PrecisionCeiling::FP64;
            cfg.geometry = { n, n, H, ch, row_offset };
            cfg.bake_set = { { "one_over_dx2", dbl( A ) },
                             { "one_over_dy2", dbl( B ) },
                             { "m2_over_dx2_p_dy2", dbl( -2.0 * ( A + B ) ) },
                             { "dx", dbl( dx ) },
                             { "dy", dbl( dy ) },
                             { "pref", dbl( pref ) } };
            const DSL::DslKernel k = DSL::emitKernel( src, cfg );

            std::vector<D2> host_in( padded );
            for ( int row = 0; row < row_offset; ++row ) {
                for ( int col = 0; col < row_offset; ++col ) {
                    const double x = double( col - H ) * dx;
                    const double y = double( row - H ) * dy;
                    double f = 0.0;
                    if ( c.field == Field::Quadratic ) f = x * x + y * y;
                    else if ( c.field == Field::Quartic ) f = x * x * x * x + y * y * y * y;
                    else f = x * x * y * y;
                    host_in[size_t( row ) * row_offset + col] = D2{ f, 0.5 * f };
                }
            }

            DeviceBuffer in_dev( dev, host_in, "stencil in" ), out_dev( dev, padded * sizeof( D2 ), "stencil out" );
            out_dev.fill( 0x5A );
            const int domain = n + 2 * ch;
            const int grid = ( domain * domain + 255 ) / 256;
            runKernel( dev, k, cfg.kernel_name, { { "in_psi", in_dev.ptr() }, { "out_psi", out_dev.ptr() } }, padded, {}, grid );
            const std::vector<D2> host_out = out_dev.download<D2>( padded );

            int mismatches = 0;
            double worst = 0.0;
            const int lo = H - ch;
            const int hi = H + n + ch; ///< one past the last interior row/column
            for ( int row = lo; row < hi; ++row ) {
                for ( int col = lo; col < hi; ++col ) {
                    const double x = double( col - H ) * dx;
                    const double y = double( row - H ) * dy;
                    double lap = 0.0;
                    const std::string name = c.name;
                    if ( name == "2d_5cell" || name == "2d_9cell" ) lap = 4.0;
                    else if ( name == "2d_9cell_4th" ) lap = 12.0 * ( x * x + y * y );
                    else if ( name == "1d_x_3cell" ) lap = 2.0;
                    else if ( name == "1d_x_5cell" ) lap = 12.0 * x * x;
                    else if ( name == "1d_y_3cell" ) lap = 2.0;
                    else if ( name == "1d_y_5cell" ) lap = 12.0 * y * y;
                    else if ( name == "mixed_dxdy" || name == "mixed_dydx" ) lap = 4.0 * x * y;
                    else if ( name == "hamilton_2d_5cell" ) lap = pref * 4.0;
                    else if ( name == "hamilton_2d_9cell_4th" ) lap = pref * 12.0 * ( x * x + y * y );

                    const D2 got = host_out[size_t( row ) * row_offset + col];
                    const double er = std::abs( got.re - lap );
                    const double ei = std::abs( got.im - 0.5 * lap );
                    const double scale = std::max( 1.0, std::abs( lap ) );
                    worst = std::max( { worst, er / scale, ei / scale } );
                    if ( er > tol * scale || ei > tol * scale ) {
                        if ( mismatches == 0 )
                            std::printf( "    first mismatch row %d col %d: got (%.17g, %.17g) expected (%.17g, %.17g)\n",
                                         row, col, got.re, got.im, lap, 0.5 * lap );
                        ++mismatches;
                    }
                }
            }
            std::printf( "  %-20s stage %d (ch=%d): worst %.3e\n", c.name, stage, ch, worst );
            CHECK( mismatches == 0,
                   ( std::string( "stencil " ) + c.name + " stage " + std::to_string( stage ) +
                     " matches the analytic derivative (interior borders + halo)" ).c_str() );

        }
    }
}
