/**
 * @file integrator_plan_test.cpp
 * @brief Pins the generated step plans against the hand-unrolled stage sequences of each scheme.
 */

#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "backend/step_dispatch.hpp"
#include "solver/iterator/step_plan.hpp"

using namespace PHOENIX;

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
 * @brief Formats a coefficient with enough digits to compare stage weights exactly.
 * @param[in] v [double] Coefficient to format.
  * @return [std::string] The formatted coefficient.
 */
static std::string fmt( double v ) {
    std::ostringstream os;
    os << std::setprecision( 17 ) << v;
    return os.str();
}

/**
 * @brief Formats a weight row as a bracketed list.
 * @param[in] w [const std::vector<double>&] Weight row to format.
  * @return [std::string] The bracketed, comma-separated list.
 */
static std::string fmtVec( const std::vector<double>& w ) {
    std::string s = "[";
    for ( std::size_t i = 0; i < w.size(); ++i ) {
        if ( i ) s += ",";
        s += fmt( w[i] );
    }
    s += "]";
    return s;
}

/**
 * @brief Renders a plan's actions in the textual form the expected sequences use.
 * @param[in] p [const StepPlan&] Plan to render.
  * @return [std::string] The rendered action sequence.
 */
static std::string describe( const StepPlan& p ) {
    std::ostringstream os;
    for ( std::size_t i = 0; i < p.actions.size(); ++i ) {
        if ( i ) os << ";";
        const StageAction& a = p.actions[i];
        switch ( a.verb ) {
            case StageVerb::CalculateK:
                os << "K" << a.index << "(" << fmt( a.w ) << "," << ( a.role == BufferRole::Current ? "C" : "B" ) << ")";
                break;
            case StageVerb::IntermediateSum:
                os << "I" << a.index << fmtVec( a.weights );
                break;
            case StageVerb::FinalSum:
                os << "F" << a.index << fmtVec( a.weights );
                break;
            case StageVerb::Error:
                os << "E" << fmtVec( a.weights );
                break;
        }
    }
    return os.str();
}

/**
 * @brief Dispatch target recording the verb call order in the same text as describe().
 * The member templates mirror the dispatcher's step verbs, so a plan's dispatch order can be
 * compared with its expected legacy sequence directly.
 */
struct FakeDispatch {
    std::string trace;
    bool first = true;

    void append( const std::string& s ) {
        if ( !first ) trace += ";";
        first = false;
        trace += s;
    }

    template <int Index>
    void calculateK( double w, BufferRole role ) {
        append( "K" + std::to_string( Index ) + "(" + fmt( w ) + "," + ( role == BufferRole::Current ? "C" : "B" ) + ")" );
    }

    template <int Index>
    void intermediateSumK( const std::vector<double>& weights ) {
        append( "I" + std::to_string( Index ) + fmtVec( weights ) );
    }

    template <int Index>
    void finalSumK( const std::vector<double>& weights ) {
        append( "F" + std::to_string( Index ) + fmtVec( weights ) );
    }

    void errorK( const std::vector<double>& weights ) {
        append( "E" + fmtVec( weights ) );
    }
};

/**
 * @brief Dispatches a generated plan through the runtime-index bridge and returns the recorded trace.
 * @param[in] plan [const StepPlan&] Plan to dispatch.
  * @return [std::string] The trace recorded by the dispatch target.
 */
static std::string dispatchTrace( const StepPlan& plan ) {
    FakeDispatch target;
    dispatchPlan( target, plan );
    return target.trace;
}

/**
 * @brief Classical fourth-order Runge-Kutta as a fixed-step scheme.
  * @return [SchemeSpec] The RK4 scheme.
 */
static SchemeSpec rk4Spec() {
    SchemeSpec s;
    s.tableau.order = 4;
    s.tableau.c = { 0.0, 0.5, 0.5, 1.0 };
    s.tableau.a = { {}, {}, { 0.5 }, { 0.0, 0.5 }, { 0.0, 0.0, 1.0 } };
    s.tableau.b = { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
    s.shape = EmbeddedShape::None;
    s.adaptive = false;
    return s;
}

/**
 * @brief Heun's second-order method as a fixed-step scheme.
  * @return [SchemeSpec] The Heun scheme.
 */
static SchemeSpec heun2Spec() {
    SchemeSpec s;
    s.tableau.order = 2;
    s.tableau.c = { 0.0, 1.0 };
    s.tableau.a = { {}, {}, { 1.0 } };
    s.tableau.b = { 0.5, 0.5 };
    s.shape = EmbeddedShape::None;
    s.adaptive = false;
    return s;
}

/**
 * @brief A single-stage first-order scheme, the narrowest plan shape.
  * @return [SchemeSpec] The single-stage scheme.
 */
static SchemeSpec newtonSpec() {
    SchemeSpec s;
    s.tableau.order = 1;
    s.tableau.c = { 0.0 };
    s.tableau.a = { {}, {} };
    s.tableau.b = { 1.0 };
    s.shape = EmbeddedShape::None;
    s.adaptive = false;
    return s;
}

/**
 * @brief Cash-Karp 5(4) as an adaptive scheme whose pair needs no extra stage.
  * @return [SchemeSpec] The Cash-Karp scheme.
 */
static SchemeSpec cashKarpSpec() {
    SchemeSpec s;
    s.tableau.order = 5;
    s.tableau.embedded_order = 4;
    s.tableau.c = { 0.0, 1.0 / 5.0, 3.0 / 10.0, 3.0 / 5.0, 1.0, 7.0 / 8.0 };
    s.tableau.a = {
        {}, {}, { 1.0 / 5.0 }, { 3.0 / 40.0, 9.0 / 40.0 }, { 3.0, -9.0 / 10.0, 6.0 / 5.0 },
        { -11.0 / 54.0, 5.0 / 2.0, -70.0 / 27.0, 35.0 / 27.0 },
        { 1631.0 / 55296.0, 175.0 / 512.0, 575.0 / 13824.0, 44275.0 / 110592.0, 253.0 / 4096.0 },
    };
    s.tableau.b = { 37.0 / 378.0, 0.0, 250.0 / 621.0, 125.0 / 594.0, 0.0, 512.0 / 1771.0 };
    s.tableau.b_hat = { 2825.0 / 27648.0, 0.0, 18575.0 / 48384.0, 13525.0 / 55296.0, 2187.0 / 6784.0, 1.0 / 4.0 };
    s.shape = EmbeddedShape::NoExtraStage;
    s.adaptive = true;
    s.adaptive_power = 1.0 / 4.0;
    return s;
}

/**
 * @brief Dormand-Prince 5(4) as an adaptive scheme that reuses the last stage as the error estimate.
  * @return [SchemeSpec] The Dormand-Prince scheme.
 */
static SchemeSpec dp45Spec() {
    SchemeSpec s;
    s.tableau.order = 5;
    s.tableau.embedded_order = 4;
    s.tableau.c = { 0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0 };
    s.tableau.a = {
        {}, {},
        { 1.0 / 5.0 },
        { 3.0 / 40.0, 9.0 / 40.0 },
        { 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0 },
        { 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0 },
        { 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0 },
        { 35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0 },
    };
    s.tableau.b = { 35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0 };
    s.tableau.b_hat = { 5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0, 92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0 };
    s.shape = EmbeddedShape::ExtraStage;
    s.adaptive = true;
    s.adaptive_power = 1.0 / 4.0;
    return s;
}

/**
 * @brief Bogacki-Shampine 3(2) as an adaptive scheme with an extra stage.
  * @return [SchemeSpec] The Bogacki-Shampine scheme.
 */
static SchemeSpec bogackiSpec() {
    SchemeSpec s;
    s.tableau.order = 3;
    s.tableau.embedded_order = 2;
    s.tableau.c = { 0.0, 1.0 / 2.0, 3.0 / 4.0, 1.0 };
    s.tableau.a = { {}, {}, { 1.0 / 2.0 }, { 0.0, 3.0 / 9.0 }, { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0 } };
    s.tableau.b = { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0 };
    s.tableau.b_hat = { 7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0 };
    s.shape = EmbeddedShape::ExtraStage;
    s.adaptive = true;
    s.adaptive_power = 1.0 / 3.0;
    return s;
}

/**
 * @brief Builds the expected `CalculateK`/`IntermediateSum` run up to the given stage.
 * @param[in] s [const SchemeSpec&] Scheme specification.
 * @param[in] up_to [int] Highest stage included.
  * @return [std::string] The expected action sequence up to stage @p up_to.
 */
static std::string prefix( const SchemeSpec& s, int up_to ) {
    const RKTableau& t = s.tableau;
    std::ostringstream os;
    bool first = true;
    const auto sep = [&] { if ( !first ) os << ";"; first = false; };
    for ( int i = 1; i <= up_to - 1; ++i ) {
        sep(); os << "K" << i << "(" << fmt( t.c[i - 1] ) << "," << ( i == 1 ? "C" : "B" ) << ")";
        sep(); os << "I" << i << fmtVec( t.a[std::size_t( i ) + 1] );
    }
    sep(); os << "K" << up_to << "(" << fmt( t.c[up_to - 1] ) << "," << ( up_to == 1 ? "C" : "B" ) << ")";
    return os.str();
}

/**
 * @brief Pins the fixed-step plans of every representative scheme, including the truncated embedded row.
 */
static void testFixedSequences() {
    std::printf( "-- unit: fixed-step generated sequences --\n" );

    const SchemeSpec rk4 = rk4Spec();
    const std::string rk4_expected = prefix( rk4, 4 ) + ";F4" + fmtVec( rk4.tableau.b );
    CHECK( describe( buildPlan( rk4, false ) ) == rk4_expected, "RK4 fixed sequence" );
    CHECK( dispatchTrace( buildPlan( rk4, false ) ) == rk4_expected, "RK4 fixed dispatch order" );

    const SchemeSpec heun = heun2Spec();
    const std::string heun_expected = prefix( heun, 2 ) + ";F2" + fmtVec( heun.tableau.b );
    CHECK( describe( buildPlan( heun, false ) ) == heun_expected, "Heun2 fixed sequence" );
    CHECK( dispatchTrace( buildPlan( heun, false ) ) == heun_expected, "Heun2 fixed dispatch order" );

    const SchemeSpec newton = newtonSpec();
    const std::string newton_expected = "K1(" + fmt( 0.0 ) + ",C);F1" + fmtVec( newton.tableau.b );
    CHECK( describe( buildPlan( newton, false ) ) == newton_expected, "Newton single-stage role" );
    CHECK( dispatchTrace( buildPlan( newton, false ) ) == newton_expected, "Newton single-stage dispatch order" );

    const SchemeSpec dp = dp45Spec();
    const std::string dp_expected = prefix( dp, 6 ) + ";F6" + fmtVec( RKTableau::firstN( dp.tableau.b, 6 ) );
    CHECK( describe( buildPlan( dp, false ) ) == dp_expected, "DP45 fixed sequence (firstN(b,6))" );
    CHECK( dispatchTrace( buildPlan( dp, false ) ) == dp_expected, "DP45 fixed dispatch order" );

    const SchemeSpec bs = bogackiSpec();
    const std::string bs_expected = prefix( bs, 3 ) + ";F3" + fmtVec( RKTableau::firstN( bs.tableau.b, 3 ) );
    CHECK( describe( buildPlan( bs, false ) ) == bs_expected, "Bogacki fixed sequence (firstN(b,3))" );
    CHECK( dispatchTrace( buildPlan( bs, false ) ) == bs_expected, "Bogacki fixed dispatch order" );
}

/**
 * @brief Pins the adaptive plan for a pair whose error estimate needs no extra stage.
 */
static void testAdaptiveNoExtraStage() {
    std::printf( "-- unit: adaptive no-extra-stage sequences --\n" );

    const SchemeSpec ck = cashKarpSpec();
    const std::string expected = prefix( ck, 6 ) + ";I6" + fmtVec( ck.tableau.b ) + ";E" + fmtVec( ck.tableau.errorRow() );
    CHECK( describe( buildPlan( ck, true ) ) == expected, "CashKarp adaptive sequence" );
    CHECK( dispatchTrace( buildPlan( ck, true ) ) == expected, "CashKarp adaptive dispatch order" );
    CHECK( buildPlan( ck, true ).adaptive, "CashKarp adaptive flag" );
}

/**
 * @brief Pins the adaptive plan for a pair that adds a stage and re-sums the truncated row.
 */
static void testAdaptiveExtraStage() {
    std::printf( "-- unit: adaptive extra-stage sequences --\n" );

    const SchemeSpec dp = dp45Spec();
    const std::vector<double> w6 = RKTableau::firstN( dp.tableau.b, 6 );
    const std::string expected = prefix( dp, 6 )
                               + ";I6" + fmtVec( w6 )
                               + ";K7(" + fmt( dp.tableau.c[6] ) + ",B)"
                               + ";E" + fmtVec( dp.tableau.errorRow() )
                               + ";I6" + fmtVec( w6 );
    CHECK( describe( buildPlan( dp, true ) ) == expected, "DP45 adaptive sequence (re-sum preserved)" );
    CHECK( dispatchTrace( buildPlan( dp, true ) ) == expected, "DP45 adaptive dispatch order" );

    const SchemeSpec bs = bogackiSpec();
    const std::vector<double> w3 = RKTableau::firstN( bs.tableau.b, 3 );
    const std::string expected_bs = prefix( bs, 3 )
                                  + ";I3" + fmtVec( w3 )
                                  + ";K4(" + fmt( bs.tableau.c[3] ) + ",B)"
                                  + ";E" + fmtVec( bs.tableau.errorRow() )
                                  + ";I3" + fmtVec( w3 );
    CHECK( describe( buildPlan( bs, true ) ) == expected_bs, "Bogacki adaptive sequence (re-sum preserved)" );
    CHECK( dispatchTrace( buildPlan( bs, true ) ) == expected_bs, "Bogacki adaptive dispatch order" );
}

/**
 * @brief Pins the stage-count bound: the widest scheme fits, one stage past it throws.
 * NSRK78 is the widest real scheme at 13 stages, so it doubles as the bound's fixture.
 */
static void testStageBound() {
    std::printf( "-- unit: stage-count bound --\n" );

    SchemeSpec nsrk;
    nsrk.tableau.order = 8;
    nsrk.tableau.embedded_order = 7;
    nsrk.tableau.c.assign( 13, 0.0 );
    nsrk.tableau.b.assign( 13, 1.0 / 13.0 );
    nsrk.tableau.b_hat = std::vector<double>( 13, 0.0 );
    nsrk.tableau.a.assign( 14, std::vector<double>{} );
    nsrk.shape = EmbeddedShape::NoExtraStage;
    nsrk.adaptive = true;
    const StepPlan p = buildPlan( nsrk, true );
    CHECK( nsrk.maxStage() == 13, "NSRK78 max stage is 13" );
    CHECK( p.actions.size() == 13 + 12 + 2, "13 CalculateK + 12 IntermediateSum + tail I13 + E" );
    CHECK( p.actions.back().verb == StageVerb::Error, "adaptive tail is the error stage" );
    CHECK( dispatchTrace( p ) == describe( p ), "NSRK78 dispatch order matches the plan" );
    CHECK( dispatchTrace( p ).find( "K13(" ) != std::string::npos, "NSRK78 dispatch reaches stage 13" );

    SchemeSpec too_wide = nsrk;
    too_wide.tableau.c.assign( 17, 0.0 );
    too_wide.tableau.b.assign( 17, 1.0 / 17.0 );
    too_wide.tableau.b_hat = std::vector<double>( 17, 0.0 );
    too_wide.tableau.a.assign( 18, std::vector<double>{} );
    bool threw = false;
    try {
        (void)buildPlan( too_wide, true );
    } catch ( const std::invalid_argument& ) {
        threw = true;
    }
    CHECK( threw, "17-stage scheme throws at buildPlan" );

    StageAction bad;
    bad.verb = StageVerb::CalculateK;
    bad.index = kMaxStagesSupported + 1;
    bool dispatch_threw = false;
    FakeDispatch target;
    try {
        dispatchStage( target, bad );
    } catch ( const std::runtime_error& ) {
        dispatch_threw = true;
    }
    CHECK( dispatch_threw, "over-index dispatch throws" );
    CHECK( target.trace.empty(), "over-index dispatch records nothing" );
}

/**
 * @brief Runs every plan case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    std::printf( "PHOENIX integrator plan test\n" );
    testFixedSequences();
    testAdaptiveNoExtraStage();
    testAdaptiveExtraStage();
    testStageBound();
    std::printf( "%d/%d checks passed\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
