/**
 * @file parser_unit_tests.cpp
 * @brief Host-only checks: parsing, precision, substitution, bake literals, backend sections, summation, DeviceArguments and the JIT cache.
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

#include "backend/kernel_key.hpp"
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
 * @brief Parses valid sources and refuses the malformed ones.
 */
void unitParser() {
    std::printf( "-- unit: parser --\n" );

    const std::string good = "# comment\n"
                             "-- Input --\n"
                             "in_wf : complex64 | complex32 & matrix\n"
                             "g_c : float64 | float32\n"
                             "gamma_c : float32\n"
                             "-- Output --\n"
                             "out_wf : complex64 | complex32 & matrix\n"
                             "-- Kernel --\n"
                             "    var x = in_wf[i];\n"
                             "    out_wf[i] = x * g_c;\n";
    PHOENIX::DSL::DslSource src;
    CHECK( !( src = PHOENIX::DSL::parseDslSource( good ) ).empty(), "parse valid source" );
    CHECK( src.scalars.size() == 2 && src.scalars[0].name == "g_c" && src.scalars[1].name == "gamma_c",
           "scalar names" );
    CHECK( src.scalars[0].types.size() == 2
               && src.scalars[0].types[0] == PHOENIX::DSL::VectorType::Float64
               && src.scalars[0].types[1] == PHOENIX::DSL::VectorType::Float32,
           "scalar declared range" );
    CHECK( src.inputs.size() == 1 && src.inputs[0].name == "in_wf", "input matrix" );
    CHECK( src.outputs.size() == 1 && src.outputs[0].name == "out_wf", "output matrix" );
    CHECK( src.body.find( "var x = in_wf[i];" ) != std::string::npos, "body stored verbatim" );

    const std::string inout = "-- Input --\n"
                              "io : complex32 & matrix\n"
                              "-- Output --\n"
                              "io : complex32 & matrix\n"
                              "-- Kernel --\n"
                              "    io[i] = io[i];\n";
    PHOENIX::DSL::ResolvedBindings rb = PHOENIX::DSL::resolveBindings( PHOENIX::DSL::parseDslSource( inout ), PHOENIX::DSL::EmitConfig{} );
    CHECK( rb.matrices.size() == 1 && rb.matrices[0].readwrite, "inout matrix deduped + readwrite" );

    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : float32\n" ), "missing kernel section" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "x : float32\n-- Kernel --\ny\n" ), "declaration outside section" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : complex64 | float32\n-- Kernel --\ny\n" ), "family mix" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : float32 | float64\n-- Kernel --\ny\n" ), "precision not highest-first" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : float32\nx : float32\n-- Kernel --\ny\n" ), "duplicate scalar" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : int32\n-- Output --\ny : float32\n-- Kernel --\ny\n" ), "scalar in output section" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\narguments : float32\n-- Kernel --\ny\n" ), "reserved name" );
    CHECK_THROWS( PHOENIX::DSL::parseDslSource( "-- Input --\nx : quantum\n-- Kernel --\ny\n" ), "unknown datatype" );
}

/**
 * @brief Resolves a declared type range against a precision ceiling.
 * The ceiling is a maximum and the declaration is a floor: when every declared
 * type exceeds the ceiling, the lowest declared type still wins.
 */
void unitPrecision() {
    std::printf( "-- unit: precision resolution --\n" );
    using namespace PHOENIX::DSL;
    const std::vector<VectorType> f64f32 = { VectorType::Float64, VectorType::Float32 };
    const std::vector<VectorType> f32f16 = { VectorType::Float32, VectorType::Float16 };
    CHECK( resolveType( f64f32, PrecisionCeiling::FP64 ) == VectorType::Float64, "fp64 ceiling -> fp64" );
    CHECK( resolveType( f64f32, PrecisionCeiling::FP32 ) == VectorType::Float32, "fp32 ceiling -> fp32 (demotion allowed)" );
    CHECK( resolveType( f32f16, PrecisionCeiling::FP16 ) == VectorType::Float16, "fp16 ceiling -> fp16" );
    CHECK( resolveType( f32f16, PrecisionCeiling::FP64 ) == VectorType::Float32, "highest declared <= ceiling" );
    CHECK( resolveType( { VectorType::Int32, VectorType::Int64 }, PrecisionCeiling::FP32 ) == VectorType::Int64,
           "ints ignore the fp ceiling, pick highest" );
    CHECK( resolveType( { VectorType::Complex64, VectorType::Complex32 }, PrecisionCeiling::FP32 )
               == VectorType::Complex32, "complex follows the ceiling" );
    CHECK( resolveType( { VectorType::Float64 }, PrecisionCeiling::FP32 ) == VectorType::Float64,
           "fp64-only clamps to fp64 (declaration floor)" );
    CHECK( resolveType( { VectorType::Float32 }, PrecisionCeiling::FP16 ) == VectorType::Float32,
           "fp32-only clamps to fp32 (declaration floor)" );
    CHECK( resolveType( f64f32, PrecisionCeiling::FP16 ) == VectorType::Float32,
           "fp16 ceiling + float32 floor -> float32" );
    CHECK( resolveType( { VectorType::Complex64, VectorType::Complex32 }, PrecisionCeiling::FP16 )
               == VectorType::Complex32, "complex has no fp16 -> complex32 floor" );
}

/**
 * @brief Accepts the literal forms baking may emit and refuses breakout attempts.
 */
void unitBakeLiterals() {
    std::printf( "-- unit: bake-literal validation --\n" );
    using namespace PHOENIX::DSL;
    CHECK( isValidBakedLiteral( "3e-06" ), "exponent literal" );
    CHECK( isValidBakedLiteral( "0.15" ), "decimal literal" );
    CHECK( isValidBakedLiteral( "0.15f" ), "float suffix" );
    CHECK( isValidBakedLiteral( "0.16666666666666666lf" ), "double suffix" );
    CHECK( isValidBakedLiteral( "-1.5" ), "negative literal" );
    CHECK( isValidBakedLiteral( "42" ), "integer literal" );
    CHECK( isValidBakedLiteral( "1.0h" ), "half suffix" );
    CHECK( isValidBakedLiteral( "0x1.8p1" ), "hex float" );
    CHECK( isValidBakedLiteral( "0, 0.5" ), "complex pair" );
    CHECK( isValidBakedLiteral( "-1.0,0.25" ), "complex pair signed, no spaces" );
    CHECK( isValidBakedLiteral( "1.0f, -0.5" ), "complex pair mixed suffix" );
    CHECK( !isValidBakedLiteral( "1.0\n#include \"x\"" ), "newline breakout" );
    CHECK( !isValidBakedLiteral( "1/*\n*/" ), "comment breakout" );
    CHECK( !isValidBakedLiteral( "1//c" ), "line-comment breakout" );
    CHECK( !isValidBakedLiteral( "\"1\"" ), "string breakout" );
    CHECK( !isValidBakedLiteral( "1#2" ), "hash breakout" );
    CHECK( !isValidBakedLiteral( "" ), "empty literal" );

    const auto is_float_literal_body = []( const std::string& lit ) {
        return lit.size() > 2 && lit.compare( lit.size() - 2, 2, "lf" ) == 0 &&
               lit.find_first_of( ".eE" ) != std::string::npos;
    };
    for ( const double v : { 0.0, 5.0, -3.0, 1e5, 0.15, 1e-300, 1.7976931348623157e308 } ) {
        const std::string lit = PHOENIX::kernelWideLiteral( v );
        CHECK( is_float_literal_body( lit ), "wide literal is a floating literal with the lf suffix" );
        CHECK( isValidBakedLiteral( lit ), "wide literal passes the bake validator" );
    }
    CHECK( PHOENIX::kernelWideLiteral( 5.0 ) == "5.0lf", "integer-valued double gains a decimal point before lf" );
    CHECK( PHOENIX::kernelWideLiteral( 0.0 ) == "0.0lf", "zero gains a decimal point before lf" );
    CHECK( std::strtod( PHOENIX::kernelWideLiteral( 0.1 ).c_str(), nullptr ) == 0.1, "wide literal round-trips the value" );
}

/**
 * @brief Rewrites scalar references to argument indices and bakes named literals.
 * @note The emitted Arguments parameter must carry an explicit @c uniform modifier;
 * Slang otherwise warns E38040.
 */
void unitSubstitution() {
    std::printf( "-- unit: substitution --\n" );
    using namespace PHOENIX::DSL;

    const std::string src_text = "-- Input --\n"
                                 "g_c : float64 | float32\n"
                                 "gamma_c : float32\n"
                                 "-- Output --\n"
                                 "out : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "    // g_c inside a comment stays g_c\n"
                                 "    float v = g_c + gamma_c; /* g_c */\n"
                                 "    out[i] = v; // g_c\n";
    EmitConfig cfg;
    cfg.kernel_name = "t";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };
    const DslKernel k = emitKernel( src_text, "t", cfg );

    int g_c_idx = -1, gamma_idx = -1;
    for ( const Binding& b : k.bindings )
        if ( b.name == "g_c" ) g_c_idx = b.index;
        else if ( b.name == "gamma_c" ) gamma_idx = b.index;
    CHECK( g_c_idx == 0 && gamma_idx == 1, "per-vector indices in declaration order" );

    CHECK( k.used_vectors.size() == 1 && k.used_vectors[0] == VectorType::Float32, "used vectors canonical" );
    CHECK( k.source.find( "arguments.float32[0]" ) != std::string::npos, "name -> arguments index" );
    CHECK( k.source.find( "// g_c inside a comment stays g_c" ) != std::string::npos, "comment untouched" );
    CHECK( k.source.find( "/* g_c */" ) != std::string::npos, "block comment untouched" );
    CHECK( k.source.find( "float v = arguments.float32[0] + arguments.float32[1];" ) != std::string::npos,
           "body rewritten with indices" );
    CHECK( k.source.find( "RWStructuredBuffer<complex<float>> out" ) != std::string::npos, "output matrix RW" );
    CHECK( k.source.find( "#include \"complex.slang\"" ) == std::string::npos, "prelude not #included" );
    CHECK( k.source.find( "cmi_conjugate" ) != std::string::npos, "prelude baked into source" );
    CHECK( k.source.find( "PHOENIX_GEOM_ROW_OFFSET 10" ) != std::string::npos, "geometry baked" );
    CHECK( k.params.size() == 2 && k.params[0].name == "out" && k.params[1].is_arguments, "params order" );
    CHECK( k.source.find( "uniform Arguments arguments," ) != std::string::npos, "Arguments param explicitly uniform" );

    EmitConfig cfg_baked = cfg;
    cfg_baked.bake_set["g_c"] = "3e-06";
    cfg_baked.bake_set["gamma_c"] = "0.15";
    const DslKernel kb = emitKernel( src_text, "tb", cfg_baked );
    CHECK( kb.source.find( "#define g_c float(3e-06)" ) != std::string::npos, "baked define with cast" );
    CHECK( kb.source.find( "#define gamma_c float(0.15)" ) != std::string::npos, "baked define 2" );
    CHECK( kb.source.find( "float v = g_c + gamma_c;" ) != std::string::npos, "baked names kept" );
    CHECK( kb.used_vectors.empty(), "no vectors when all scalars baked" );
    CHECK( kb.source.find( "struct Arguments" ) == std::string::npos, "no Arguments struct when fully baked" );

    EmitConfig cfg_bad = cfg;
    cfg_bad.bake_set["g_c"] = "1/*break*/";
    CHECK_THROWS( emitKernel( src_text, "tbad", cfg_bad ), "invalid baked literal refused" );

    const std::string dot_src = "-- Input --\ng_c : float32\n-- Output --\nout : complex32 & matrix\n-- Kernel --\n    out[i] = arguments.g_c + g_c;\n";
    const DslKernel kd = emitKernel( dot_src, "tdot", cfg );
    CHECK( kd.source.find( "arguments.g_c + arguments.float32[0]" ) != std::string::npos,
           "member access untouched, standalone replaced" );
}

/**
 * @brief Bakes the #if feature flags ahead of the emitted body.
 */
void unitFlagDefines() {
    std::printf( "-- unit: feature-flag defines --\n" );
    using namespace PHOENIX::DSL;

    const std::string src_text = "-- Input --\n"
                                 "in_wf : complex32 & matrix\n"
                                 "w : float64 | float32\n"
                                 "-- Output --\n"
                                 "out_wf : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "#if PHOENIX_USE_TETM\n"
                                 "    out_wf[i] = in_wf[i] + w;\n"
                                 "#else\n"
                                 "    out_wf[i] = in_wf[i] - w;\n"
                                 "#endif\n";
    EmitConfig cfg;
    cfg.kernel_name = "tflags";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };
    cfg.flag_defines["PHOENIX_USE_TETM"] = "1";
    const DslKernel k = emitKernel( src_text, "tflags", cfg );

    CHECK( k.source.find( "#define PHOENIX_USE_TETM 1" ) != std::string::npos, "flag define baked" );
    CHECK( k.source.find( "#if PHOENIX_USE_TETM" ) != std::string::npos, "#if block passed through" );
    CHECK( k.source.find( "#else" ) != std::string::npos, "#else passed through" );
    CHECK( k.defines.at( "PHOENIX_USE_TETM" ) == "1", "flag recorded in the bake set" );
    CHECK( k.source.find( "in_wf[i] + arguments.float32[0];" ) != std::string::npos, "unbaked scalar rewritten" );

    EmitConfig cfg_bad = cfg;
    cfg_bad.flag_defines["PHOENIX_USE_TETM"] = "1 /*break*/";
    CHECK_THROWS( emitKernel( src_text, "tflags_bad", cfg_bad ), "invalid flag literal refused" );
}

/**
 * @brief Drops bindings that only a non-selected backend branch references.
 * The target is baked as PHOENIX_TARGET_CUDA/VULKAN, so the host-side usage
 * analysis resolves the same branch the compiler will.
 */
void unitBackendSections() {
    std::printf( "-- unit: backend-specialized sections --\n" );
    using namespace PHOENIX::DSL;

    const std::string src_text = "-- Input --\n"
                                 "in_cuda : complex32 & matrix\n"
                                 "in_vk : complex32 & matrix\n"
                                 "in_common : complex32 & matrix\n"
                                 "g_c : float32\n"
                                 "-- Output --\n"
                                 "out_wf : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "#if PHOENIX_TARGET_CUDA\n"
                                 "    out_wf[i] = in_cuda[i] * g_c;\n"
                                 "#elif PHOENIX_TARGET_VULKAN\n"
                                 "    out_wf[i] = in_vk[i] + g_c;\n"
                                 "#else\n"
                                 "    out_wf[i] = in_common[i];\n"
                                 "#endif\n";

    EmitConfig cfg;
    cfg.kernel_name = "target_sections";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };

    const auto usedOf = []( const DslKernel& k, const std::string& n ) {
        for ( const Binding& b : k.bindings )
            if ( b.name == n ) return b.used;
        return false;
    };

    const DslKernel kc = emitKernel( src_text, "target_sections", cfg );
    CHECK( kc.source.find( "#define PHOENIX_TARGET_CUDA 1" ) != std::string::npos, "CUDA target define = 1" );
    CHECK( kc.source.find( "#define PHOENIX_TARGET_VULKAN 0" ) != std::string::npos, "Vulkan target define = 0" );
    CHECK( usedOf( kc, "in_cuda" ), "CUDA branch binding used under CUDA" );
    CHECK( !usedOf( kc, "in_vk" ), "Vulkan branch binding unused under CUDA" );
    CHECK( !usedOf( kc, "in_common" ), "else branch binding unused under CUDA" );

    EmitConfig vk = cfg;
    vk.target = DslTarget::Vulkan;
    const DslKernel kv = emitKernel( src_text, "target_sections", vk );
    CHECK( kv.source.find( "#define PHOENIX_TARGET_VULKAN 1" ) != std::string::npos, "Vulkan target define = 1" );
    CHECK( usedOf( kv, "in_vk" ), "Vulkan branch binding used under Vulkan" );
    CHECK( !usedOf( kv, "in_cuda" ), "CUDA branch binding unused under Vulkan" );
    CHECK( !usedOf( kv, "in_common" ), "else branch binding unused under Vulkan" );

    const std::string else_src = "-- Input --\n"
                                 "in_cuda : complex32 & matrix\n"
                                 "in_vk : complex32 & matrix\n"
                                 "in_common : complex32 & matrix\n"
                                 "-- Output --\n"
                                 "out_wf : complex32 & matrix\n"
                                 "-- Kernel --\n"
                                 "#if PHOENIX_TARGET_CUDA\n"
                                 "    out_wf[i] = in_cuda[i];\n"
                                 "#elif PHOENIX_NOT_A_TARGET\n"
                                 "    out_wf[i] = in_vk[i];\n"
                                 "#else\n"
                                 "    out_wf[i] = in_common[i];\n"
                                 "#endif\n";
    const DslKernel ke = emitKernel( else_src, "target_else", vk );
    CHECK( usedOf( ke, "in_common" ), "#else taken when all branches false" );
    CHECK( !usedOf( ke, "in_cuda" ) && !usedOf( ke, "in_vk" ), "unselected branches are dead" );

    const std::string nested_src = "-- Input --\n"
                                   "a : complex32 & matrix\n"
                                   "b : complex32 & matrix\n"
                                   "c : complex32 & matrix\n"
                                   "-- Output --\n"
                                   "out_wf : complex32 & matrix\n"
                                   "-- Kernel --\n"
                                   "#if PHOENIX_TARGET_CUDA\n"
                                   "    #if PHOENIX_USE_TETM\n"
                                   "        out_wf[i] = a[i];\n"
                                   "    #else\n"
                                   "        out_wf[i] = b[i];\n"
                                   "    #endif\n"
                                   "#else\n"
                                   "    out_wf[i] = c[i];\n"
                                   "#endif\n";
    EmitConfig nested = cfg;
    nested.flag_defines["PHOENIX_USE_TETM"] = "1";
    const DslKernel kn = emitKernel( nested_src, "target_nested", nested );
    CHECK( usedOf( kn, "a" ) && !usedOf( kn, "b" ) && !usedOf( kn, "c" ), "nested #if inside active CUDA branch" );
    EmitConfig nested_vk = nested;
    nested_vk.target = DslTarget::Vulkan;
    const DslKernel knv = emitKernel( nested_src, "target_nested", nested_vk );
    CHECK( usedOf( knv, "c" ) && !usedOf( knv, "a" ) && !usedOf( knv, "b" ), "nested block dead under Vulkan" );
}

/**
 * @brief Emits the summation kernel for the sum, error and complex-dt modes.
 */
void unitSummation() {
    std::printf( "-- unit: summation emitter --\n" );
    using namespace PHOENIX::DSL;

    SummationOptions opts;
    opts.weights = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    opts.mode = SummationMode::SumToInput;
    const SummationSpec spec = emitSummationSource( opts );
    CHECK( spec.baked_weights.size() == 4, "four baked weights" );
    CHECK( spec.baked_weights.at( "w0" ) == "0.16666666666666666lf", "weight literal double suffix" );

    EmitConfig cfg;
    cfg.kernel_name = "sum_to_input";
    cfg.ceiling = PrecisionCeiling::FP32;
    cfg.geometry = { 8, 8, 1, 0, 10 };
    cfg.bake_set = spec.baked_weights;
    const DslKernel k = emitKernel( spec.source, cfg );

    CHECK( k.source.find( "var res = w0 * k[i + 0 * stage_stride]" ) != std::string::npos, "sum term 0" );
    CHECK( k.source.find( "w3 * k[i + 3 * stage_stride]" ) != std::string::npos, "sum term 3" );
    CHECK( k.source.find( "out[i] = in[i] + arguments.float32[0] * res;" ) != std::string::npos, "real-dt update" );
    CHECK( k.source.find( "#define w0 float(0.16666666666666666lf)" ) != std::string::npos, "weight baked with cast" );
    CHECK( k.source.find( "StructuredBuffer<complex<float>> in" ) != std::string::npos, "input matrix complex32" );

    SummationOptions oc = opts;
    oc.complex_dt = true;
    const DslKernel kc = emitKernel( emitSummationSource( oc ).source, cfg );
    CHECK( kc.source.find( "cmi_conjugate(arguments.float32[0] * res)" ) != std::string::npos, "complex-dt update" );

    SummationOptions oe = opts;
    oe.mode = SummationMode::Error;
    const DslKernel ke = emitKernel( emitSummationSource( oe ).source, cfg );
    CHECK( ke.source.find( "rk_error[i] = cabs2(arguments.float32[0] * res);" ) != std::string::npos, "error reset" );
    CHECK( ke.source.find( "RWStructuredBuffer<float> rk_error" ) != std::string::npos, "error buffer is real RW" );
    CHECK( ke.source.find( "RWStructuredBuffer<complex<float>> rk_error" ) == std::string::npos, "error buffer not complex" );

    SummationOptions ov = opts;
    ov.elements_per_thread = kSummationElementsPerThread;
    const SummationSpec specv = emitSummationSource( ov );
    EmitConfig cfgv = cfg;
    cfgv.elements_per_thread = ov.elements_per_thread;
    cfgv.bake_set = specv.baked_weights;
    const DslKernel kv = emitKernel( specv.source, cfgv );
    const std::string ept_lit = std::to_string( kSummationElementsPerThread );
    CHECK( kv.source.find( "#define PHOENIX_EPT " + ept_lit ) != std::string::npos, "EPT define baked" );
    CHECK( kv.source.find( "phx_tidx * PHOENIX_EPT" ) != std::string::npos, "vectorized loop over the flat index" );
    CHECK( kv.source.find( "phx_domain" ) != std::string::npos, "domain bound present" );
    CHECK( kv.source.find( "const int i = phx_row_offset" ) == std::string::npos, "vectorized prologue does not declare i" );
    CHECK( k.source.find( "const int i = phx_row_offset" ) != std::string::npos, "classic prologue declares i" );
    CHECK( k.source.find( "PHOENIX_EPT" ) == std::string::npos, "classic source has no EPT define" );

    CHECK_THROWS( emitSummationSource( SummationOptions{} ), "no weights refused" );
}

/**
 * @brief Applies the system summation hook to the emitted kernel.
 * The GP hook reproduces the reference dwTerm() arithmetic exactly, the reservoir
 * read is gated on the baked feature flags, and a per-component slice must not
 * leak another component's statement.
 */
void unitSummationHook() {
    std::printf( "-- unit: summation hook (system document -> emitter) --\n" );
    using namespace PHOENIX;
    using namespace PHOENIX::DSL;
    using namespace PHOENIX::System;

    const SystemParseResult gp = parseSystemSource( kSystemSource_gpscalar, "gpscalar" );
    CHECK( gp.ok() && gp.document.summation.has_value(), "gpscalar hook present" );
    if ( !gp.ok() || !gp.document.summation ) return;

    const ScalarCatalog& cat = solverScalarCatalog();

    const auto usedOf = []( const DslKernel& k, const std::string& n ) {
        for ( const Binding& b : k.bindings )
            if ( b.name == n ) return b.used;
        return false;
    };

    const auto emitFor = [&]( const SystemDocument& doc, const std::string& component,
                              bool reservoir, bool stochastic ) {
        SummationOptions opts;
        opts.weights = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
        opts.mode = SummationMode::SumToInput;
        const std::map<std::string, int> guards = { { "PHOENIX_USE_RESERVOIR", reservoir ? 1 : 0 },
                                                    { "PHOENIX_USE_STOCHASTIC", stochastic ? 1 : 0 } };
        applySummationHook( doc, cat, guards, component, opts );
        const SummationSpec spec = emitSummationSource( opts );
        EmitConfig cfg;
        cfg.kernel_name = "hook_test";
        cfg.ceiling = PrecisionCeiling::FP32;
        cfg.geometry = { 8, 8, 1, 0, 10 };
        cfg.bake_set = spec.baked_weights;
        cfg.bake_set["R"] = "1.0";
        cfg.bake_set["gamma_c"] = "0.15";
        cfg.bake_set["dV"] = "0.01";
        cfg.flag_defines = { { "PHOENIX_USE_RESERVOIR", reservoir ? "1" : "0" },
                             { "PHOENIX_USE_STOCHASTIC", stochastic ? "1" : "0" } };
        return emitKernel( spec.source, cfg );
    };

    const DslKernel k = emitFor( gp.document, "psi", true, true );
    CHECK( k.source.find( "w_sum * dW[i] * csqrt((R * in_n[i] + gamma_c) / (4.0 * dV))" ) != std::string::npos,
           "hook reproduces the dwTerm arithmetic" );
    CHECK( k.source.find( "StructuredBuffer<complex<float>> dW" ) != std::string::npos, "hook declares dW input" );
    CHECK( k.source.find( "StructuredBuffer<complex<float>> in_n" ) != std::string::npos, "hook declares in_n input" );
    CHECK( usedOf( k, "dW" ) && usedOf( k, "in_n" ), "reservoir+stochastic hook uses dW and in_n" );

    const DslKernel knr = emitFor( gp.document, "psi", false, true );
    CHECK( knr.source.find( "w_sum * dW[i] * sqrt(gamma_c / (4.0 * dV))" ) != std::string::npos,
           "no-reservoir branch injected" );
    CHECK( !usedOf( knr, "in_n" ), "no in_n when the reservoir is off" );

    const DslKernel koff = emitFor( gp.document, "psi", true, false );
    CHECK( !usedOf( koff, "dW" ), "no dW when stochastic is off" );

    const SystemParseResult te = parseSystemSource( kSystemSource_gptetm, "gptetm" );
    CHECK( te.ok() && te.document.summation.has_value(), "gptetm hook present" );
    if ( te.ok() && te.document.summation ) {
        const DslKernel kte = emitFor( te.document, "psi_minus", true, true );
        CHECK( kte.source.find( "out[i] = out[i] + w_sum * dW[i] * csqrt((R * in_n_minus[i] + gamma_c) / (4.0 * dV));" )
                   != std::string::npos,
               "gptetm minus slice binds in_n_minus" );
        CHECK( kte.source.find( "psi_plus" ) == std::string::npos, "gptetm minus slice drops the plus statement" );
    }
}

/**
 * @brief In-memory Buffer mirroring BufferCUDA's persistence rules, with no CUDA.
 */
class FakeBuffer : public PHOENIX::Buffer {
   public:
    FakeBuffer( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name )
        : bytes_( bytes ), flags_( flags ), name_( name ), dev_( bytes, 0 ), host_( bytes, 0 ) {}

    void* devicePtr() override { return dev_.data(); }
    void* hostPtr() override { return host_.data(); }
    void get() override { host_ = dev_; }
    void set() override { dev_ = host_; }
    PHOENIX::DeviceAddress deviceAddress() override { return reinterpret_cast<PHOENIX::DeviceAddress>( dev_.data() ); }
    void copyIn( size_t offset, size_t bytes, const void* src ) override {
        std::memcpy( dev_.data() + offset, src, bytes );
    }
    void copyOut( size_t offset, size_t bytes, void* dst ) override {
        std::memcpy( dst, dev_.data() + offset, bytes );
    }
    void zeroDevice() override { dev_.assign( bytes_, 0 ); }
    bool persistentHost() const override { return flags_ == PHOENIX::BufferPersistence::PersistentHost || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    bool persistentDevice() const override { return flags_ == PHOENIX::BufferPersistence::PersistentDevice || flags_ == PHOENIX::BufferPersistence::PersistentBoth; }
    size_t sizeBytes() const override { return bytes_; }
    void freeDevice() override { dev_.assign( bytes_, 0 ); }
    void freeHost() override { host_.assign( bytes_, 0 ); }

   private:
    size_t bytes_;
    PHOENIX::BufferPersistence flags_;
    std::string name_;
    std::vector<std::uint8_t> dev_, host_;
};

/**
 * @brief Exercises create, lookup, set and sync on the param model.
 */
void unitDeviceArguments() {
    std::printf( "-- unit: DeviceArguments param model --\n" );
    using namespace PHOENIX::DSL;

    auto fakeFactory = []( size_t bytes, PHOENIX::BufferPersistence flags, const std::string& name ) {
        return std::make_unique<FakeBuffer>( bytes, flags, name );
    };
    PHOENIX::DeviceArguments params( fakeFactory );

    CHECK( params.createParameter( "g_c", VectorType::Float32, 3e-6 ) == 0, "float32 param index 0" );
    CHECK( params.createParameter( "gamma", VectorType::Float64, 0.15 ) == 0, "float64 param index 0" );
    CHECK( params.createParameter( "iters", VectorType::Int32, 5 ) == 0, "int32 param index 0" );
    CHECK( params.createParameter( "omega", VectorType::Float32, 1.5 ) == 1, "second float32 param index 1" );
    CHECK( params.createParameter( "alpha", VectorType::Complex64, 1.5 ) == 0, "complex64 param index 0" );
    CHECK_THROWS( params.createParameter( "g_c", VectorType::Float32 ), "duplicate param refused" );

    CHECK( params.has( "g_c" ) && !params.has( "nope" ), "has()" );
    VectorType t;
    PHOENIX::DeviceArguments::Index idx = 999;
    CHECK( params.lookup( "g_c", t, idx ) && t == VectorType::Float32 && idx == 0, "lookup g_c" );
    CHECK( params.lookup( "omega", t, idx ) && t == VectorType::Float32 && idx == 1, "lookup omega" );
    CHECK( params.lookup( "gamma", t, idx ) && t == VectorType::Float64 && idx == 0, "lookup gamma" );
    CHECK( !params.lookup( "nope", t, idx ), "lookup unknown" );

    CHECK( params.getParameter( "g_c" ) == 3e-6, "initial g_c" );
    params.setParameter( "g_c", 4e-6 );
    CHECK( params.getParameter( "g_c" ) == 4e-6, "set/get g_c" );
    params.setParameter( "alpha", 1.0, -2.5 );
    CHECK( params.getParameter( "alpha" ) == 1.0, "complex re stored" );
    CHECK_THROWS( params.setParameter( "g_c", 1.0, 2.0 ), "re/im setter refused for non-complex" );
    CHECK_THROWS( params.getParameter( "nope" ), "getParameter unknown refused" );
    CHECK_THROWS( params.setParameter( "nope", 1.0 ), "setParameter unknown refused" );

    CHECK( params.count( VectorType::Float32 ) == 2, "float32 vector has 2 slots" );
    CHECK( params.count( VectorType::Float64 ) == 1, "float64 vector has 1 slot" );
    CHECK( params.count( VectorType::Int32 ) == 1, "int32 vector has 1 slot" );
    CHECK( params.count( VectorType::Complex64 ) == 1, "complex64 vector has 1 slot" );
    CHECK( params.count( VectorType::Float16 ) == 0, "float16 not stored" );
    CHECK( params.devicePtr( VectorType::Float16 ) == nullptr, "no float16 device buffer" );

    params.syncToDevice();
    const float* f32 = static_cast<const float*>( params.devicePtr( VectorType::Float32 ) );
    CHECK( f32 && f32[0] == 4e-6f && f32[1] == 1.5f, "float32 bytes synced (packed as float)" );
    const double* f64 = static_cast<const double*>( params.devicePtr( VectorType::Float64 ) );
    CHECK( f64 && f64[0] == 0.15, "float64 bytes synced" );
    const std::int32_t* i32 = static_cast<const std::int32_t*>( params.devicePtr( VectorType::Int32 ) );
    CHECK( i32 && i32[0] == 5, "int32 bytes synced" );
    const double* c64 = static_cast<const double*>( params.devicePtr( VectorType::Complex64 ) );
    CHECK( c64 && c64[0] == 1.0 && c64[1] == -2.5, "complex64 re/im synced" );

    params.setParameter( "omega", 9.0 );
    params.syncToDevice();
    CHECK( static_cast<const float*>( params.devicePtr( VectorType::Float32 ) )[1] == 9.0f, "re-sync picks up the update" );
}

/**
 * @brief Checks the disk-cache key and the miss/store/hit cycle.
 */
void unitJitCache() {
    std::printf( "-- unit: JitCache disk cache --\n" );
    using namespace PHOENIX::DSL;

    const std::string dir = ( fs::temp_directory_path()
                              / ( "phoenix_cache_test_" + std::to_string( g_checks ) ) ).string();

    const std::string tag = jitToolchainTag( "cuda", "-arch=sm_86", "RTX 3070 Ti", "12040" );
    const std::string k1 = JitCache::keyFor( "some emitted source", tag );
    CHECK( k1 == JitCache::keyFor( "some emitted source", tag ), "cache key deterministic" );
    CHECK( JitCache::keyFor( "other source", tag ) != k1, "source is part of the key" );
    CHECK( JitCache::keyFor( "some emitted source", jitToolchainTag( "cuda", "-arch=sm_80", "RTX 3070 Ti", "12040" ) ) != k1,
           "arch is part of the key" );
    CHECK( JitCache::keyFor( "some emitted source", jitToolchainTag( "cuda", "-arch=sm_86", "RTX 4090", "12040" ) ) != k1,
           "device is part of the key" );
    CHECK( JitCache::keyFor( "some emitted source", jitToolchainTag( "cuda", "-arch=sm_86", "RTX 3070 Ti", "11000" ) ) != k1,
           "driver is part of the key" );

    JitCache cache( dir );
    std::string ptx;
    CHECK( !cache.load( k1, ptx ), "cache miss before store" );
    cache.store( k1, "some ptx bytes" );
    CHECK( cache.load( k1, ptx ) && ptx == "some ptx bytes", "cache hit round-trip" );
    cache.store( k1, "" );
    CHECK( !cache.load( k1, ptx ), "empty entry treated as a miss" );

    fs::remove_all( dir );
    CHECK( true, "cache test cleanup" );
}
