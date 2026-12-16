/**
 * @file envelope_emitter_test.cpp
 * @brief Host-only unit tests for the DSL envelope emitter.
 *
 * Covers the generated helper, the body rewrite, the input and scalar surgery, the fp64
 * literal form, the stage-time rewrite, and that an empty @c env_slots leaves the emitted
 * source untouched.
 */

#include <cstdio>
#include <stdexcept>
#include <string>

#include "dsl/emitter.hpp"
#include "dsl/envelope_emitter.hpp"

using namespace PHOENIX::DSL;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

/**
 * @brief True when @p hay contains @p needle.
 * @param[in] hay [const std::string&] Text to search.
 * @param[in] needle [const std::string&] Substring to look for.
  * @return [bool] True when @p hay contains @p needle.
 */
static bool has( const std::string& hay, const std::string& needle ) {
    return hay.find( needle ) != std::string::npos;
}

/**
 * @brief One gaussian layer with ring, charge and momentum terms.
 * @return [EnvSlotSpec] The populated slot specification.
 */
static EnvSlotSpec makeSpec() {
    EnvSlotSpec s;
    s.slot = "pump";
    s.complex_family = false;
    s.elem = VectorType::Float64;
    EnvLayerSpec layer;
    EnvTermSpec t;
    t.amp = 100;
    t.width_x = 4;
    t.width_y = 5;
    t.x = 1;
    t.y = -2;
    t.exponent = 1;
    t.normalize = false;
    t.ring = true;
    t.m = 2;
    t.k0_x = 0.3;
    t.k0_y = -0.1;
    t.behavior = 1; ///< add
    t.move.kind = 1; ///< linear
    t.move.p1 = 1.5;
    t.move.p2 = -0.25;
    layer.terms.push_back( t );
    layer.inline_layer = true; ///< device-computed slot
    s.layers.push_back( layer );
    return s;
}

/**
 * @brief Geometry whose stage stride matches the padded 40x40 subgrid.
 * @return [EnvGeometry] The populated geometry.
 */
static EnvGeometry makeGeo() {
    EnvGeometry g;
    g.L_x = 20;
    g.L_y = 20;
    g.dx = 0.5;
    g.dy = 0.5;
    g.N_c = 40;
    g.N_r = 40;
    g.halo = 1;
    g.row_offset = 42;
    g.stage_stride = 42 * 42;
    return g;
}

/**
 * @brief Source with one envelope input, one amplitude input and a rewritable body.
 * @return [DslSource] The populated source.
 */
static DslSource makeSource() {
    DslSource src;
    src.inputs.push_back( { "pump", { VectorType::Float64, VectorType::Float32 }, false } );
    src.inputs.push_back( { "pump_amp", { VectorType::Complex64, VectorType::Complex32 }, false } );
    src.outputs.push_back( { "out_psi", { VectorType::Complex64, VectorType::Complex32 }, false } );
    src.scalars.push_back( { "w", { VectorType::Float64, VectorType::Float32 } } );
    src.body = "    out_psi[i] = cmul_scalar(pump[i + k * stage_stride], pump_amp[k]);\n";
    return src;
}

/** @brief Checks the generated helper's signature and its expanded arithmetic. */
static void testHelperText() {
    std::printf( "-- unit: generated helper --\n" );
    const std::string fn = emitEnvelopeFunction( makeSpec(), makeGeo(), VectorType::Float64 );
    CHECK( has( fn, "double phx_env_pump(int idx, int ox, int oy, double t)" ), "helper signature (real slot)" );
    CHECK( has( fn, "const int k = idx / 1764" ), "layer decoded from the linear index" );
    CHECK( has( fn, "const int pr = cell / 42" ), "padded row decoded" );
    CHECK( has( fn, "const int gxi = ox + pc - 1" ), "halo-corrected global column" );
    CHECK( has( fn, "atan2(rx, ry)" ), "charge phase" );
    CHECK( has( fn, "cexp(" ), "complex exponential used" );
    CHECK( has( fn, "return creal(v)" ), "real slot returns the real part" );
    CHECK( !has( fn, "phx_env_origin" ), "the helper takes the origin as scalars, not the buffer" );

    EnvSlotSpec cs = makeSpec();
    cs.elem = VectorType::Complex64;
    const std::string cf = emitEnvelopeFunction( cs, makeGeo(), VectorType::Complex64 );
    CHECK( has( cf, "complex<double> phx_env_pump(" ), "helper signature (complex slot)" );
    CHECK( has( cf, "return v;" ), "complex slot returns the value" );
}

/** @brief Checks that a periodic axis wraps the decoded halo node into the grid and a wall axis does not. */
static void testPeriodicWrap() {
    std::printf( "-- unit: periodic seam --\n" );
    EnvGeometry g = makeGeo();
    const std::string wall = emitEnvelopeFunction( makeSpec(), g, VectorType::Float64 );
    CHECK( has( wall, "const int gxi = ox + pc - 1;" ) && has( wall, "const int gyi = oy + pr - 1;" ), "no wrap without periodic axes" );

    g.periodic_x = true;
    const std::string px = emitEnvelopeFunction( makeSpec(), g, VectorType::Float64 );
    CHECK( has( px, "const int gxi = (((ox + pc - 1) % 40) + 40) % 40;" ), "a periodic column wraps into [0, N_c)" );
    CHECK( has( px, "const int gyi = oy + pr - 1;" ), "the wall row stays unwrapped" );

    g.periodic_y = true;
    const std::string pxy = emitEnvelopeFunction( makeSpec(), g, VectorType::Float64 );
    CHECK( has( pxy, "const int gyi = (((oy + pr - 1) % 40) + 40) % 40;" ), "a periodic row wraps into [0, N_r)" );
}

/** @brief Checks the body rewrite, the input and scalar surgery, and that only a bare code reference to the slot is rejected. */
static void testInjection() {
    std::printf( "-- unit: body rewrite + input surgery --\n" );
    DslSource src = makeSource();
    EmitConfig cfg;
    cfg.ceiling = PrecisionCeiling::FP64;
    cfg.env_slots = { makeSpec() };
    cfg.env_geometry = makeGeo();

    const std::string prelude = injectEnvelopeCompute( src, cfg );
    CHECK( has( prelude, "phx_env_pump" ), "prelude carries the helper" );
    CHECK( has( src.body, "phx_env_pump(i + k * stage_stride, phx_env_origin[0], phx_env_origin[1], t)" ),
           "read rewritten to the helper call" );
    CHECK( !has( src.body, "pump[" ), "no matrix read remains" );

    bool has_pump = false, has_amp = false, has_origin = false, has_t = false;
    for ( const auto& m : src.inputs ) {
        if ( m.name == "pump" ) has_pump = true;
        if ( m.name == "pump_amp" ) has_amp = true;
        if ( m.name == kEnvelopeOriginBinding ) has_origin = true;
    }
    for ( const auto& s : src.scalars )
        if ( s.name == "t" ) has_t = true;
    CHECK( !has_pump, "the slot matrix input is dropped" );
    CHECK( has_amp, "the temporal amplitude input is kept" );
    CHECK( has_origin, "the origin input is declared" );
    CHECK( has_t, "the time scalar is declared" );

    DslSource commented = makeSource();
    commented.body = "    // the pump term; /* pump */ \"pump\"\n" + commented.body;
    bool comment_ok = true;
    try {
        (void)injectEnvelopeCompute( commented, cfg );
    } catch ( const std::exception& ) {
        comment_ok = false;
    }
    CHECK( comment_ok, "a slot name in a comment or string is not a bare read" );

    DslSource bare = makeSource();
    bare.body += "    var p = pump;\n";
    bool bare_rejected = false;
    try {
        (void)injectEnvelopeCompute( bare, cfg );
    } catch ( const std::exception& ) {
        bare_rejected = true;
    }
    CHECK( bare_rejected, "a bare slot reference is still rejected" );
}

/** @brief Checks that an inline slot emits the helper and a cached slot does not. */
static void testEmitKernelInlineAndCached() {
    std::printf( "-- unit: emitKernel inline vs cached --\n" );
    const DslSource src = makeSource();

    EmitConfig cfg;
    cfg.kernel_name = "k_inline";
    cfg.ceiling = PrecisionCeiling::FP64;
    cfg.geometry = { 40, 40, 1, 0, 42 };
    cfg.env_slots = { makeSpec() };
    cfg.env_geometry = makeGeo();
    const DslKernel inline_k = emitKernel( src, cfg );
    CHECK( has( inline_k.source, "phx_env_pump(" ), "inline kernel carries the helper" );
    CHECK( has( inline_k.source, "phx_env_origin" ), "inline kernel declares the origin param" );
    CHECK( !has( inline_k.source, "pump[i + k * stage_stride]" ), "inline kernel has no cached read" );
    bool origin_param = false;
    for ( const ParamSpec& p : inline_k.params )
        if ( p.name == kEnvelopeOriginBinding ) origin_param = true;
    CHECK( origin_param, "origin is a kernel parameter" );

    EmitConfig cached = cfg;
    cached.kernel_name = "k_cached";
    cached.env_slots.clear();
    cached.env_geometry = {};
    const DslKernel cached_k = emitKernel( src, cached );
    CHECK( !has( cached_k.source, "phx_env_" ), "cached kernel has no generated helper" );
    CHECK( has( cached_k.source, "pump[i + k * stage_stride]" ), "cached kernel keeps the matrix read" );

    const DslKernel again = emitKernel( src, cfg );
    CHECK( inline_k.source == again.source, "inline emission is deterministic" );
}

/** @brief Checks the helper emitted for a custom multi-point move. */
static void testCustomMoveHelper() {
    std::printf( "-- unit: custom-move helper --\n" );
    EnvSlotSpec s = makeSpec();
    s.layers[0].terms[0].move = EnvMoveSpec{};
    s.layers[0].terms[0].move.kind = 5;
    s.layers[0].terms[0].move.points = { 0.0, 0.0, 0.0, 1.0, 2.0, 3.0 };
    const std::string fn = emitEnvelopeFunction( s, makeGeo(), VectorType::Float64 );
    CHECK( has( fn, "double mox = double(0.0lf)" ), "custom move declares mox" );
    CHECK( has( fn, "double moy = double(0.0lf)" ), "custom move declares moy" );
    CHECK( has( fn, "if (t <= double(0.0lf))" ), "first-point clamp" );
    CHECK( has( fn, "else if (t >= double(1.0lf))" ), "last-point clamp" );
    CHECK( has( fn, "mox = double(0.0lf) + a * (double(2.0lf) - double(0.0lf))" ), "linear segment for x" );
    CHECK( has( fn, "moy = double(0.0lf) + a * (double(3.0lf) - double(0.0lf))" ), "linear segment for y" );
    CHECK( has( fn, "rx = cx - double(1.0lf) - mox" ), "relative x uses the moved offset" );
}

/** @brief Checks a slot with one cached and one device-computed layer. */
static void testHybrid() {
    std::printf( "-- unit: hybrid slot --\n" );
    EnvSlotSpec s = makeSpec();               ///< layer 0: moving, inline
    EnvLayerSpec stat = s.layers[0];
    stat.terms[0].move = EnvMoveSpec{};       ///< static
    stat.inline_layer = false;
    s.layers[0].inline_layer = true;
    s.layers.insert( s.layers.begin(), stat ); ///< layer 0 static, layer 1 moving

    const std::string fn = emitEnvelopeFunction( s, makeGeo(), VectorType::Float64, true,
                                                 EnvLayerFilter::All );
    CHECK( has( fn, "StructuredBuffer<double> pump" ), "hybrid helper takes the cache buffer" );
    CHECK( has( fn, "if (k == 0) return pump[idx];" ), "cached layer reads the matrix" );
    CHECK( has( fn, "if (k == 1)" ), "moving layer is computed inline" );

    const std::string fill = emitEnvelopeFunction( s, makeGeo(), VectorType::Float64, false,
                                                   EnvLayerFilter::CachedOnly );
    CHECK( !has( fill, "StructuredBuffer" ), "fill helper has no cache parameter" );
    CHECK( !has( fill, "t * " ) && has( fill, "if (k == 0)" ), "fill helper emits the cached layer only" );

    DslSource src = makeSource();
    EmitConfig cfg;
    cfg.kernel_name = "k_hybrid";
    cfg.ceiling = PrecisionCeiling::FP64;
    cfg.geometry = { 40, 40, 1, 0, 42 };
    cfg.env_slots = { s };
    cfg.env_geometry = makeGeo();
    const DslKernel k = emitKernel( src, cfg );
    CHECK( has( k.source, "phx_env_pump(" ) && has( k.source, ", pump)" ),
           "call site passes the matrix for a hybrid slot" );
    bool pump_param = false;
    for ( const ParamSpec& p : k.params )
        if ( p.name == "pump" ) pump_param = true;
    CHECK( pump_param, "hybrid keeps the matrix as a kernel parameter" );
}

/**
 * @brief Checks the term-combining rules of the behaviour chain.
 * The first term seeds the accumulator directly: combining with the unseeded
 * @c v made the multiply and adaptive behaviours silent no-ops.
 */
static void testBehaviourChain() {
    std::printf( "-- unit: behaviour chain emission --\n" );
    EnvSlotSpec s = makeSpec();
    s.layers[0].terms[0].behavior = 1; ///< add
    std::string fn = emitEnvelopeFunction( s, makeGeo(), VectorType::Float64 );
    CHECK( has( fn, "v = ct;" ), "the first term assigns v directly (seeds the accumulator)" );
    CHECK( !has( fn, "v = cadd(v, ct);" ), "the first term never combines with the unseeded buffer" );

    s.layers[0].terms[0].behavior = 8 | 1; ///< adaptive + add
    fn = emitEnvelopeFunction( s, makeGeo(), VectorType::Float64 );
    CHECK( !has( fn, "cmul_scalar(v," ), "the first adaptive term does not read the unseeded buffer" );
    CHECK( has( fn, "v = ct;" ), "the first adaptive term seeds the layer" );

    EnvSlotSpec two = makeSpec();
    two.layers[0].terms[0].behavior = 1; ///< add
    EnvTermSpec mul = two.layers[0].terms[0];
    mul.behavior = 2 | 16; ///< multiply + complex
    two.layers[0].terms.push_back( mul );
    fn = emitEnvelopeFunction( two, makeGeo(), VectorType::Float64 );
    CHECK( has( fn, "v = cmul(v, ct);" ), "multiply+complex multiplies instead of falling through" );

    two.layers[0].terms[1].behavior = 1;
    fn = emitEnvelopeFunction( two, makeGeo(), VectorType::Float64 );
    CHECK( has( fn, "v = cadd(v, ct);" ), "a later add combines with the seeded value" );

    two.layers[0].terms[1].behavior = 8 | 16;
    fn = emitEnvelopeFunction( two, makeGeo(), VectorType::Float64 );
    CHECK( has( fn, "v = cadd(v, ct);" ), "a bare adaptive+complex term combines as add" );
}

/**
 * @brief Checks the helper of a temporal operator chain: per-term temporal factors evaluated
 * from `t`, the modifiers and every combine operator in host precedence.
 */
static void testTemporalChain() {
    std::printf( "-- unit: temporal chain emission --\n" );
    EnvSlotSpec s = makeSpec();
    s.complex_family = true;
    s.elem = VectorType::Complex64;
    s.layers[0].terms[0].move = EnvMoveSpec{};
    s.layers[0].terms[0].behavior = 1; ///< add, no temporal factor
    EnvTermSpec b = s.layers[0].terms[0];
    b.behavior = 128; ///< max
    EnvTemporalSpec gauss;
    gauss.kind = 4;
    gauss.t0 = 20;
    gauss.sigma = 10;
    gauss.freq = 1;
    EnvTemporalSpec cosine = gauss;
    cosine.kind = 2;
    cosine.freq = 0.5;
    EnvTemporalSpec iexp = gauss;
    iexp.kind = 1;
    iexp.freq = 0.25;
    b.temporals = { gauss, cosine, iexp };
    s.layers[0].terms.push_back( b );

    std::string fn = emitEnvelopeFunction( s, makeGeo(), VectorType::Complex64 );
    const std::size_t second = fn.find( "v = ct;" );
    CHECK( second != std::string::npos, "the first term seeds the accumulator" );
    CHECK( fn.find( "tf = " ) > second, "the first term carries no temporal factor" );
    CHECK( has( fn, "complex<double> tf = complex<double>(double(1.0lf));" ), "the temporal factor starts at one" );
    CHECK( has( fn, "const double dt = t - double(20.0lf);" ), "each factor is evaluated from the helper's t" );
    CHECK( has( fn, "tf = cmul_scalar(tf, exp(double(-0.5lf) * pow(p * p, double(1.0lf))));" ), "gauss factor mirrors gaussian_envelope" );
    CHECK( has( fn, "tf = cmul_scalar(tf, exp(double(-0.5lf) * p * p) * (double(1.0lf) + cos(double(0.5lf) * dt)) / double(2.0lf));" ),
           "cos factor mirrors gaussian_oscillator" );
    CHECK( has( fn, "tf = cmul(tf, cexp(complex<double>(-(dt * dt) / (double(2.0lf) * double(10.0lf) * double(10.0lf)), -(double(0.25lf) * dt))));" ),
           "iexp factor mirrors gaussian_complex_oscillator" );
    CHECK( has( fn, "ct = cmul(ct, tf);" ), "the factor multiplies the term before combining" );
    CHECK( has( fn, "if (cabs2(ct) > cabs2(v)) v = ct;" ), "max keeps the larger magnitude" );

    const struct {
        int behavior;
        const char* text;
        const char* label;
    } ops[] = {
        { 32, "v = csub(v, ct);", "subtract" },
        { 64, "if (cabs2(ct) > double(1.0000000000000001e-30lf)) v = cdiv(v, ct);", "guarded divide" },
        { 256, "if (cabs2(ct) < cabs2(v)) v = ct;", "min" },
        { 512, "v = cmul_scalar(cadd(v, ct), double(0.5lf));", "average" },
        { 4 | 2, "v = ct;\n        }\n    }", "replace wins over multiply" },
        { 1 | 1024, "ct = cconj(ct);", "conjugate modifier" },
        { 1 | 2048, "ct = complex<double>(creal(ct), double(0.0lf));", "real modifier" },
        { 1 | 4096, "ct = complex<double>(double(0.0lf), cimag(ct));", "imag modifier" },
    };
    for ( const auto& op : ops ) {
        s.layers[0].terms[1].behavior = op.behavior;
        fn = emitEnvelopeFunction( s, makeGeo(), VectorType::Complex64 );
        CHECK( has( fn, op.text ), op.label );
    }
    CHECK( fn.find( "ct = complex<double>(double(0.0lf), cimag(ct));" ) < fn.find( "v = cadd(v, ct);" ),
           "modifiers apply before the combine" );
}

/**
 * @brief Checks that the fp64 helper bakes `lf` literals and the fp32 helper keeps its plain form.
 * Slang reads an unsuffixed floating literal as `float`, so a `double(0.1)` constant would only be
 * fp32-accurate.
 */
static void testLiteralPrecision() {
    std::printf( "-- unit: literal precision --\n" );
    EnvSlotSpec s = makeSpec();
    s.layers[0].terms[0].x = 0.1;
    const std::string f64 = emitEnvelopeFunction( s, makeGeo(), VectorType::Float64 );
    CHECK( has( f64, "rx = cx - double(0.10000000000000001lf) - mox" ), "fp64 constant carries the lf suffix" );
    CHECK( has( f64, "const double wxi = double(4.0lf);" ), "an integer-valued fp64 constant gets a decimal point" );
    CHECK( !has( f64, "double(0.10000000000000001)" ), "no unsuffixed fp64 constant remains" );
    s.elem = VectorType::Float32;
    const std::string f32 = emitEnvelopeFunction( s, makeGeo(), VectorType::Float32 );
    CHECK( has( f32, "rx = cx - float(0.10000000000000001) - mox" ), "fp32 constant keeps its plain form" );
    CHECK( !has( f32, "lf)" ), "fp32 helper has no double literal" );
    CHECK( doubleLiteral( 5.0 ) == "5.0lf" && doubleLiteral( 0.25 ) == "0.25lf" && doubleLiteral( 1e-30 ) == "1.0000000000000001e-30lf",
           "doubleLiteral forms" );
}

/**
 * @brief Checks the stage-time rewrite: with `stage_time` every read of `t`, the injected
 * envelope call included, becomes `(t + w * dt)`, `dt` is declared, and without it `t` stays.
 */
static void testStageTime() {
    std::printf( "-- unit: stage time --\n" );
    CHECK( replaceIdentifier( "a = t + s.t; // t\nb = tt * t;", "t", "(T)" ) == "a = (T) + s.t; // t\nb = tt * (T);",
           "replaceIdentifier skips members, comments and longer identifiers" );

    DslSource src = makeSource();
    src.body += "    out_psi[i] = cmul_scalar(out_psi[i], t);\n";
    src.scalars.push_back( { "t", { VectorType::Float64, VectorType::Float32 } } );
    EmitConfig cfg;
    cfg.kernel_name = "k_stage";
    cfg.ceiling = PrecisionCeiling::FP64;
    cfg.geometry = { 40, 40, 1, 0, 42 };
    cfg.env_slots = { makeSpec() };
    cfg.env_geometry = makeGeo();
    cfg.bake_set["w"] = "0.5lf";
    const DslKernel plain = emitKernel( src, cfg );
    cfg.stage_time = true;
    const DslKernel staged = emitKernel( src, cfg );

    bool t_plain = false, dt_plain = false, t_staged = false, dt_staged = false, w_baked = false;
    for ( const Binding& b : plain.bindings ) {
        if ( b.name == "t" ) t_plain = true;
        if ( b.name == "dt" ) dt_plain = true;
    }
    for ( const Binding& b : staged.bindings ) {
        if ( b.name == "t" ) t_staged = true;
        if ( b.name == "dt" ) dt_staged = true;
        if ( b.name == "w" && b.baked_value == "0.5lf" ) w_baked = true;
    }
    CHECK( t_plain && !dt_plain, "without stage_time only t is bound" );
    CHECK( t_staged && dt_staged && w_baked, "stage_time binds t and dt and keeps the baked w" );
    CHECK( has( plain.source, "phx_env_origin[1], arguments.float64[" ), "without stage_time the helper reads t" );
    CHECK( !has( plain.source, " + w * " ), "without stage_time no stage offset is added" );
    CHECK( has( staged.source, "phx_env_origin[1], (arguments.float64[" ), "the envelope call receives the stage time" );
    CHECK( has( staged.source, "cmul_scalar(out_psi[i], (arguments.float64[" ), "a body read of t receives the stage time" );
    const std::size_t first = staged.source.find( " + w * arguments.float64[" );
    CHECK( first != std::string::npos && staged.source.find( " + w * arguments.float64[", first + 1 ) != std::string::npos,
           "both reads add w * dt" );

    DslSource no_t = makeSource();
    EmitConfig cached = cfg;
    cached.env_slots.clear();
    cached.env_geometry = {};
    EmitConfig cached_plain = cached;
    cached_plain.stage_time = false;
    CHECK( emitKernel( no_t, cached ).source == emitKernel( no_t, cached_plain ).source,
           "stage_time leaves a body that never reads t byte-identical" );
}

/**
 * @brief Runs every unit and returns non-zero on any failure.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    std::setvbuf( stdout, nullptr, _IONBF, 0 );
    try {
        testHelperText();
        testCustomMoveHelper();
        testHybrid();
        testInjection();
        testPeriodicWrap();
        testEmitKernelInlineAndCached();
        testBehaviourChain();
        testTemporalChain();
        testLiteralPrecision();
        testStageTime();
    } catch ( const std::exception& e ) {
        ++g_failures;
        std::printf( "FAIL: uncaught exception: %s\n", e.what() );
    }

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ENVELOPE EMITTER CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
