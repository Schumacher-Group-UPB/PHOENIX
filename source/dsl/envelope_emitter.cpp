/**
 * @file envelope_emitter.cpp
 * @brief Emits the spatial-envelope helper functions and rewrites slot reads to call them.
 */

#include "dsl/envelope_emitter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include "misc/string_util.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief Whole-identifier presence in code, so `pump` does not match `pump_amp`.
 * @param[in] hay [const std::string&] Slang text to search.
 * @param[in] needle [const std::string&] Identifier to look for.
 * @return [bool] True when @p needle occurs as a whole identifier token in code; false for an empty needle.
 * @note Skips comments, string literals and `.needle` member accesses, the same spans
 *       rewriteSlotReads() leaves untouched, so a slot named in a comment is not a read.
 */
bool containsIdent( const std::string& hay, const std::string& needle ) {
    if ( needle.empty() ) return false;
    const std::size_t n = hay.size();
    std::size_t p = 0;
    bool member = false;
    while ( p < n ) {
        const char c = hay[p];
        if ( c == '/' && p + 1 < n && ( hay[p + 1] == '/' || hay[p + 1] == '*' ) ) {
            const bool line = hay[p + 1] == '/';
            const std::size_t close = line ? hay.find( '\n', p ) : hay.find( "*/", p + 2 );
            p = close == std::string::npos ? n : close + ( line ? 0 : 2 );
            member = false;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t close = hay.find( c, p + 1 );
            p = close == std::string::npos ? n : close + 1;
            member = false;
            continue;
        }
        if ( Str::isIdentStart( (unsigned char)c ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( (unsigned char)hay[e] ) ) ++e;
            if ( !member && hay.compare( p, e - p, needle ) == 0 && e - p == needle.size() ) return true;
            member = false;
            p = e;
            continue;
        }
        member = c == '.';
        ++p;
    }
    return false;
}

/**
 * @brief A baked literal in the real type @p R.
 * A `double` literal carries the `lf` suffix (doubleLiteral()), because Slang reads an
 * unsuffixed floating literal as `float` and would round the constant to fp32 before the cast.
 * @param[in] R [const std::string&] Real type name, e.g. "float" or "double".
 * @param[in] v [double] Literal value.
 * @return [std::string] Slang expression `R(v)` with 17 significant digits.
 */
std::string lit( const std::string& R, double v ) {
    if ( R == "double" ) return R + "(" + doubleLiteral( v ) + ")";
    char buf[48];
    std::snprintf( buf, sizeof( buf ), "%.17g", v );
    return R + "(" + buf + ")";
}

/**
 * @brief The x offset a move produces at @p t.
 * @param[in] m [const EnvMoveSpec&] Move description; kind 1 is linear, 2 circular, 3 oscillating.
 * @param[in] R [const std::string&] Real type name.
 * @param[in] t [const std::string&] Slang expression naming the time.
 * @return [std::string] Slang expression for the x offset; zero for other kinds.
 * @note Must mirror `Envelope::evaluateEnvelopeMove`, which is the reference for the math.
 */
std::string moveOffsetX( const EnvMoveSpec& m, const std::string& R, const std::string& t ) {
    switch ( m.kind ) {
        case 1: return lit( R, m.p1 ) + " * " + t;
        case 2: return lit( R, m.p1 ) + " * (cos(" + lit( R, m.p2 ) + " * " + t + ") - " + lit( R, 1.0 ) + ")";
        case 3: return lit( R, m.p1 ) + " * sin(" + lit( R, m.p3 ) + " * " + t + ")";
        default: return lit( R, 0.0 );
    }
}
/**
 * @brief The y offset a move produces at @p t.
 * @param[in] m [const EnvMoveSpec&] Move description; kind 1 is linear, 2 circular, 3 oscillating.
 * @param[in] R [const std::string&] Real type name.
 * @param[in] t [const std::string&] Slang expression naming the time.
 * @return [std::string] Slang expression for the y offset; zero for other kinds.
 */
std::string moveOffsetY( const EnvMoveSpec& m, const std::string& R, const std::string& t ) {
    switch ( m.kind ) {
        case 1: return lit( R, m.p2 ) + " * " + t;
        case 2: return lit( R, m.p1 ) + " * sin(" + lit( R, m.p2 ) + " * " + t + ")";
        case 3: return lit( R, m.p2 ) + " * sin(" + lit( R, m.p3 ) + " * " + t + ")";
        default: return lit( R, 0.0 );
    }
}
/**
 * @brief The rotation angle a move produces at @p t.
 * @param[in] m [const EnvMoveSpec&] Move description; only kind 4 rotates.
 * @param[in] R [const std::string&] Real type name.
 * @param[in] t [const std::string&] Slang expression naming the time.
 * @return [std::string] Slang expression for the angle; zero for non-rotating kinds.
 */
std::string moveAngle( const EnvMoveSpec& m, const std::string& R, const std::string& t ) {
    if ( m.kind == 4 ) return lit( R, m.p1 ) + " * " + t;
    return lit( R, 0.0 );
}

/**
 * @brief Emits the offsets of a custom move (kind 5) as a clamped piecewise-linear chain.
 * @param[in] m [const EnvMoveSpec&] Custom move whose points are (time, x, y) triples.
 * @param[in] R [const std::string&] Real type name.
 * @return [std::string] Slang statements declaring `mox` and `moy`; zero when there are no points.
 * @note Must mirror `Envelope::evaluateCustomMove`.
 */
std::string emitCustomMove( const EnvMoveSpec& m, const std::string& R ) {
    std::ostringstream o;
    const std::size_t n = m.points.size() / 3;
    o << "            " << R << " mox = " << lit( R, 0.0 ) << ";\n";
    o << "            " << R << " moy = " << lit( R, 0.0 ) << ";\n";
    if ( n == 0 ) return o.str();
    auto pt = [&]( std::size_t i ) { return lit( R, m.points[i * 3 + 0] ); };
    auto px = [&]( std::size_t i ) { return lit( R, m.points[i * 3 + 1] ); };
    auto py = [&]( std::size_t i ) { return lit( R, m.points[i * 3 + 2] ); };
    o << "            if (t <= " << pt( 0 ) << ") { mox = " << px( 0 ) << "; moy = " << py( 0 ) << "; }\n";
    o << "            else if (t >= " << pt( n - 1 ) << ") { mox = " << px( n - 1 ) << "; moy = " << py( n - 1 ) << "; }\n";
    for ( std::size_t i = 0; i + 1 < n; ++i ) {
        o << "            else if (t <= " << pt( i + 1 ) << ") { const " << R << " a = (t - " << pt( i ) << ") / ("
          << pt( i + 1 ) << " - " << pt( i ) << "); mox = " << px( i ) << " + a * (" << px( i + 1 ) << " - " << px( i )
          << "); moy = " << py( i ) << " + a * (" << py( i + 1 ) << " - " << py( i ) << "); }\n";
    }
    o << "            else { mox = " << px( n - 1 ) << "; moy = " << py( n - 1 ) << "; }\n";
    return o.str();
}

/**
 * @brief Emits the statements multiplying one term's temporal factors into `tf`.
 * @param[in] temporals [const std::vector<EnvTemporalSpec>&] The term's non-constant temporal components.
 * @param[in] R [const std::string&] Real type name.
 * @param[in] C [const std::string&] Complex type name.
 * @return [std::string] Slang statements declaring `tf` and multiplying every component into it.
 * @note Must mirror `Envelope::temporalComponentValue` and the host helpers `gaussian_envelope`
 * (gauss, `freq` is the power), `gaussian_oscillator` (cos) and `gaussian_complex_oscillator` (iexp).
 */
std::string emitTemporalFactor( const std::vector<EnvTemporalSpec>& temporals, const std::string& R,
                                const std::string& C ) {
    std::ostringstream o;
    o << "            " << C << " tf = " << C << "(" << lit( R, 1.0 ) << ");\n";
    for ( const EnvTemporalSpec& ts : temporals ) {
        o << "            { const " << R << " dt = t - " << lit( R, ts.t0 ) << ";\n";
        switch ( ts.kind ) {
            case 1:
                o << "              tf = cmul(tf, cexp(" << C << "(-(dt * dt) / (" << lit( R, 2.0 ) << " * "
                  << lit( R, ts.sigma ) << " * " << lit( R, ts.sigma ) << "), -(" << lit( R, ts.freq )
                  << " * dt)))); }\n";
                break;
            case 2:
                o << "              const " << R << " p = dt / " << lit( R, ts.sigma ) << ";\n";
                o << "              tf = cmul_scalar(tf, exp(" << lit( R, -0.5 ) << " * p * p) * (" << lit( R, 1.0 )
                  << " + cos(" << lit( R, ts.freq ) << " * dt)) / " << lit( R, 2.0 ) << "); }\n";
                break;
            default:
                o << "              const " << R << " p = dt / " << lit( R, ts.sigma ) << ";\n";
                o << "              tf = cmul_scalar(tf, exp(" << lit( R, -0.5 ) << " * pow(p * p, "
                  << lit( R, ts.freq ) << "))); }\n";
                break;
        }
    }
    return o.str();
}

/**
 * @brief The statement combining the term value `ct` into the accumulator `v`.
 * @param[in] behavior [int] The term's `Envelope::Behavior` bitmask.
 * @param[in] first [bool] True for the layer's first term, which seeds `v`.
 * @param[in] R [const std::string&] Real type name.
 * @return [std::string] One Slang statement.
 * @note Mirrors the host `combineContribution`: precedence replace, divide, multiply,
 * subtract, add, max, min, average; no combine bit adds, and a near-zero divisor leaves `v`.
 */
std::string emitCombine( int behavior, bool first, const std::string& R ) {
    if ( first || ( behavior & 4 ) ) return "            v = ct;\n";
    if ( behavior & 64 ) return "            if (cabs2(ct) > " + lit( R, 1e-30 ) + ") v = cdiv(v, ct);\n";
    if ( behavior & 2 ) return "            v = cmul(v, ct);\n";
    if ( behavior & 32 ) return "            v = csub(v, ct);\n";
    if ( behavior & 1 ) return "            v = cadd(v, ct);\n";
    if ( behavior & 128 ) return "            if (cabs2(ct) > cabs2(v)) v = ct;\n";
    if ( behavior & 256 ) return "            if (cabs2(ct) < cabs2(v)) v = ct;\n";
    if ( behavior & 512 ) return "            v = cmul_scalar(cadd(v, ct), " + lit( R, 0.5 ) + ");\n";
    return "            v = cadd(v, ct);\n";
}

/**
 * @brief Emits one layer's accumulation body.
 * The first term seeds the accumulator with its own contribution, so it never reads the
 * zero-initialised `v` — which matters for `adaptive`, since it scales by the running
 * value. Each term applies adaptive and complex to its amplitude, then its temporal
 * factors (a temporal operator chain only), then the conjugate, real and imag modifiers,
 * and finally exactly one combine operator (see emitCombine()), all in the order of the
 * host `Envelope::calculate`. The flags are tested rather than the value, so a combined
 * mask such as multiply-plus-complex cannot fall through, and a bare adaptive or complex
 * term combines as an add.
 * @param[in] layer [const EnvLayerSpec&] Layer whose terms are accumulated into `v`.
 * @param[in] geo [const EnvGeometry&] Grid geometry used to map indices to coordinates.
 * @param[in] R [const std::string&] Real type name.
 * @param[in] C [const std::string&] Complex type name.
 * @return [std::string] Slang statements, one block per term.
 */
std::string emitLayerBody( const EnvLayerSpec& layer, const EnvGeometry& geo,
                           const std::string& R, const std::string& C ) {
    std::ostringstream o;
    bool first = true;
    for ( const EnvTermSpec& term : layer.terms ) {
        const std::string cx = term.local
            ? R + "(-1.0) + " + R + "(2.0) * col / (" + lit( R, geo.N_c ) + " - " + R + "(1.0))"
            : lit( R, -geo.L_x / 2.0 ) + " + " + lit( R, geo.dx ) + " * col";
        const std::string cy = term.local
            ? R + "(-1.0) + " + R + "(2.0) * row / (" + lit( R, geo.N_r ) + " - " + R + "(1.0))"
            : lit( R, -geo.L_y / 2.0 ) + " + " + lit( R, geo.dy ) + " * row";
        const std::string ang = moveAngle( term.move, R, "t" );

        o << "        {\n";
        o << "            const " << R << " cx = " << cx << ";\n";
        o << "            const " << R << " cy = " << cy << ";\n";
        if ( term.move.kind == 5 ) {
            o << emitCustomMove( term.move, R );
        } else {
            o << "            const " << R << " mox = " << moveOffsetX( term.move, R, "t" ) << ";\n";
            o << "            const " << R << " moy = " << moveOffsetY( term.move, R, "t" ) << ";\n";
        }
        o << "            " << R << " rx = cx - " << lit( R, term.x ) << " - mox;\n";
        o << "            " << R << " ry = cy - " << lit( R, term.y ) << " - moy;\n";
        if ( term.move.kind == 4 ) {
            o << "            { const " << R << " ca = cos(" << R << "(" << ang << ")); const " << R
              << " sa = sin(" << R << "(" << ang << "));\n";
            o << "              const " << R << " tx = rx * ca - ry * sa; ry = rx * sa + ry * ca; rx = tx; }\n";
        }
        o << "            const " << R << " wxi = " << lit( R, term.width_x ) << ";\n";
        o << "            const " << R << " wyi = " << lit( R, term.width_y ) << ";\n";
        o << "            const " << R << " r2 = (rx / wxi) * (rx / wxi) + (ry / wyi) * (ry / wyi);\n";
        o << "            const " << R << " ef = " << R << "(0.5) * r2;\n";
        o << "            const " << R << " r = sqrt(r2);\n";
        const std::string p = lit( R, term.exponent );
        const std::string pi = "phx_pi<" + R + ">()";
        o << "            " << R << " exf = " << R << "(1.0);\n";
        switch ( term.shape ) {
            case 1: o << "            exf = pow(" << R << "(1.0) / cosh(r), " << p << ");\n"; break;
            case 2: o << "            exf = pow(" << R << "(1.0) / (" << R << "(1.0) + r2), " << p << ");\n"; break;
            case 3: o << "            exf = (r <= " << R << "(1.0)) ? " << R << "(1.0) : " << R << "(0.0);\n"; break;
            case 4: o << "            exf = pow(max(" << R << "(0.0), " << R << "(1.0) - r2), " << p << ");\n"; break;
            case 5: o << "            exf = pow(abs(sin(" << pi << " * max(r, " << R << "(1e-12))) / ("
                      << pi << " * max(r, " << R << "(1e-12)))), " << p << ");\n"; break;
            case 6: o << "            exf = pow(exp(-r), " << p << ");\n"; break;
            case 7: o << "            exf = cos(" << R << "(2.0) * " << pi << " * rx / wxi) * cos("
                      << R << "(2.0) * " << pi << " * ry / wyi);\n"; break;
            case 8: o << "            exf = pow(exp(-(abs(rx / wxi) + abs(ry / wyi))), " << p << ");\n"; break;
            default:
                if ( term.outer_exponent )
                    o << "            exf = pow(exp(-ef), " << p << ");\n";
                else
                    o << "            exf = exp(-pow(ef, " << p << "));\n";
                break;
        }
        o << "            const " << R << " pf = "
          << ( term.ring ? ( term.shape == 0 ? std::string( "0.5 * r2" ) : std::string( "r2" ) )
                         : ( R + "(1.0)" ) )
          << ";\n";
        o << "            " << C << " ampl = " << C << "(" << lit( R, term.amp ) << ");\n";
        if ( term.normalize ) {
            const double denom = std::sqrt( 2.0 * std::numbers::pi * term.width_x * term.width_y );
            o << "            ampl = cdiv_scalar(ampl, " << lit( R, denom ) << ");\n";
        }
        if ( ( term.behavior & 8 ) && !first )
            o << "            ampl = cmul_scalar(v, " << lit( R, term.amp ) << ");\n";
        if ( term.behavior & 16 )
            o << "            ampl = " << C << "(" << R << "(0.0), creal(ampl));\n";
        if ( term.m != 0 )
            o << "            const " << C << " ch = cexp(" << C << "(" << R << "(0.0), " << R << "(" << term.m
              << ") * atan2(rx, ry)));\n";
        else
            o << "            const " << C << " ch = " << C << "(" << R << "(1.0));\n";
        if ( term.k0_x != 0.0 || term.k0_y != 0.0 )
            o << "            const " << C << " mo = cexp(" << C << "(" << R << "(0.0), " << lit( R, term.k0_x ) << " * rx + " << lit( R, term.k0_y ) << " * ry));\n";
        else
            o << "            const " << C << " mo = " << C << "(" << R << "(1.0));\n";
        const bool rewrites_ct = !term.temporals.empty() || ( term.behavior & ( 1024 | 2048 | 4096 ) );
        o << "            " << ( rewrites_ct ? "" : "const " ) << C
          << " ct = cmul(cmul(cmul_scalar(cmul_scalar(ampl, pf), exf), ch), mo);\n";
        if ( !term.temporals.empty() ) {
            o << emitTemporalFactor( term.temporals, R, C );
            o << "            ct = cmul(ct, tf);\n";
        }
        if ( term.behavior & 1024 )
            o << "            ct = cconj(ct);\n";
        if ( term.behavior & 2048 )
            o << "            ct = " << C << "(creal(ct), " << lit( R, 0.0 ) << ");\n";
        if ( term.behavior & 4096 )
            o << "            ct = " << C << "(" << lit( R, 0.0 ) << ", cimag(ct));\n";
        o << emitCombine( term.behavior, first, R );
        o << "        }\n";
        first = false;
    }
    return o.str();
}

/**
 * @brief Rewrites `slot[expr]` reads into calls to the generated envelope helper.
 * @param[in] body [const std::string&] Kernel body text.
 * @param[in] slot [const std::string&] Slot whose reads are rewritten.
 * @param[in] with_cache [bool] When true the helper also receives the slot as a cache argument.
 * @param[in] with_cells [bool] When true the helper also receives the level cell map.
 * @return [std::string] Body with each `slot[expr]` replaced by the helper call.
 * @note Skips comments, string literals and `.slot` member accesses, so only a real
 *       matrix read is rewritten.
 */
std::string rewriteSlotReads( const std::string& body, const std::string& slot, bool with_cache, bool with_cells ) {
    std::string out;
    out.reserve( body.size() + 32 );
    const std::size_t n = body.size();
    std::size_t p = 0;
    char prev = '\0';
    while ( p < n ) {
        const char c = body[p];
        if ( c == '/' && p + 1 < n && body[p + 1] == '/' ) {
            const std::size_t nl = body.find( '\n', p );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( body, p, end - p );
            p = end;
            prev = '\n';
            continue;
        }
        if ( c == '/' && p + 1 < n && body[p + 1] == '*' ) {
            const std::size_t close = body.find( "*/", p + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( body, p, end - p );
            p = end;
            prev = '/';
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t close = body.find( c, p + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, p, end - p );
            p = end;
            prev = c;
            continue;
        }
        if ( Str::isIdentStart( (unsigned char)c ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( (unsigned char)body[e] ) ) ++e;
            const std::string id = body.substr( p, e - p );
            if ( id == slot && prev != '.' ) {
                std::size_t k = e;
                while ( k < n && std::isspace( (unsigned char)body[k] ) ) ++k;
                if ( k < n && body[k] == '[' ) {
                    int depth = 0;
                    std::size_t close = std::string::npos;
                    for ( std::size_t q = k; q < n; ++q ) {
                        if ( body[q] == '[' ) ++depth;
                        else if ( body[q] == ']' && --depth == 0 ) { close = q; break; }
                    }
                    if ( close != std::string::npos ) {
                        const std::string expr = body.substr( k + 1, close - k - 1 );
                        out += envelopeCallExpression( slot, expr, with_cache, with_cells );
                        p = close + 1;
                        prev = ')';
                        continue;
                    }
                }
            }
            out.append( body, p, e - p );
            p = e;
            prev = body[e - 1];
            continue;
        }
        out.push_back( c );
        prev = c;
        ++p;
    }
    return out;
}

}

std::string envelopeRealType( VectorType elem ) {
    switch ( elem ) {
        case VectorType::Float16: return "float";
        case VectorType::Float32: return "float";
        case VectorType::Float64: return "double";
        case VectorType::Complex32: return "float";
        case VectorType::Complex64: return "double";
        default: return "double";
    }
}

std::string envelopeCallExpression( const std::string& slot, const std::string& index_expr, bool with_cache, bool with_cells ) {
    std::string s = "phx_env_" + slot + "(" + index_expr + ", " + kEnvelopeOriginBinding + "[0], "
                    + kEnvelopeOriginBinding + "[1], t";
    if ( with_cache ) s += ", " + slot;
    if ( with_cells ) s += std::string( ", " ) + kEnvelopeCellsBinding;
    return s + ")";
}

/**
 * @brief True when at least one of @p slot's layers is cached rather than inlined.
 * @param[in] slot [const EnvSlotSpec&] Slot to inspect.
 * @return [bool] True when any layer of @p slot is not inlined.
 * @note A hybrid helper takes the matrix and returns `cache[idx]` for its cached layers.
 */
bool slotIsHybrid( const EnvSlotSpec& slot ) {
    for ( const EnvLayerSpec& l : slot.layers )
        if ( !l.inline_layer ) return true;
    return false;
}

std::string emitEnvelopeFunction( const EnvSlotSpec& slot, const EnvGeometry& geo, VectorType elem,
                                  bool with_cache, EnvLayerFilter filter ) {
    if ( slot.layers.empty() ) return {};
    const std::string R = envelopeRealType( elem );
    const bool cplx = elem == VectorType::Complex32 || elem == VectorType::Complex64;
    const std::string C = "complex<" + R + ">";

    std::ostringstream o;
    o << "// envelope '" << slot.slot << "' -- generated from the parsed system + --envelope\n";
    o << ( cplx ? C : R ) << " phx_env_" << slot.slot << "(int idx, int ox, int oy, " << R << " t";
    if ( with_cache ) o << ", StructuredBuffer<" << slangElementType( elem ) << "> " << slot.slot;
    const bool on_level = geo.level > 0;
    if ( on_level ) o << ", StructuredBuffer<int> " << kEnvelopeCellsBinding;
    o << ")\n{\n";
    o << "    const int k = idx / " << geo.stage_stride << ";\n";
    o << "    const int cell = idx - k * " << geo.stage_stride << ";\n";
    if ( on_level ) {
        o << "    const int gxi = " << kEnvelopeCellsBinding << "[2 * cell];\n";
        o << "    const int gyi = " << kEnvelopeCellsBinding << "[2 * cell + 1];\n";
        o << "    if (gxi < 0 || gyi < 0) return " << ( cplx ? C + "(" + R + "(0.0))" : R + "(0.0)" ) << ";\n";
        const std::string scale = lit( R, std::ldexp( 1.0, -geo.level ) );
        o << "    const " << R << " col = (" << R << "(gxi) + " << R << "(0.5)) * " << scale << " - " << R << "(0.5);\n";
        o << "    const " << R << " row = (" << R << "(gyi) + " << R << "(0.5)) * " << scale << " - " << R << "(0.5);\n";
    } else {
        o << "    const int pr = cell / " << geo.row_offset << ";\n";
        o << "    const int pc = cell - pr * " << geo.row_offset << ";\n";
        const auto wrapped = []( const std::string& origin, const std::string& pos, int n, bool periodic, int halo ) {
            const std::string raw = origin + " + " + pos + " - " + std::to_string( halo );
            if ( !periodic ) return raw;
            const std::string size = std::to_string( n );
            return "(((" + raw + ") % " + size + ") + " + size + ") % " + size;
        };
        o << "    const int gxi = " << wrapped( "ox", "pc", geo.N_c, geo.periodic_x, geo.halo ) << ";\n";
        o << "    const int gyi = " << wrapped( "oy", "pr", geo.N_r, geo.periodic_y, geo.halo ) << ";\n";
        o << "    const " << R << " col = " << R << "(gxi);\n";
        o << "    const " << R << " row = " << R << "(gyi);\n";
    }

    if ( with_cache ) {
        for ( int g = 0; g < (int)slot.layers.size(); ++g )
            if ( !slot.layers[g].inline_layer )
                o << "    if (k == " << g << ") return " << slot.slot << "[idx];\n";
    }

    o << "    " << C << " v = " << C << "(" << R << "(0.0));\n";
    for ( int g = 0; g < (int)slot.layers.size(); ++g ) {
        const bool want = ( filter == EnvLayerFilter::All ) ? slot.layers[g].inline_layer
                                                            : !slot.layers[g].inline_layer;
        if ( !want ) continue;
        o << "    if (k == " << g << ")\n    {\n";
        o << emitLayerBody( slot.layers[g], geo, R, C );
        o << "    }\n";
    }
    o << "    return " << ( cplx ? "v" : "creal(v)" ) << ";\n";
    o << "}\n";
    return o.str();
}

std::string injectEnvelopeCompute( DslSource& src, const EmitConfig& cfg ) {
    if ( cfg.env_slots.empty() ) return {};

    std::string prelude;
    bool rewrote = false;
    for ( const EnvSlotSpec& spec : cfg.env_slots ) {
        const bool hybrid = slotIsHybrid( spec );
        prelude += emitEnvelopeFunction( spec, cfg.env_geometry, spec.elem, hybrid, EnvLayerFilter::All );
        prelude += "\n";

        const auto is_slot = [&]( const DeclaredMatrix& m ) { return m.name == spec.slot; };
        const bool is_input = std::any_of( src.inputs.begin(), src.inputs.end(), is_slot );
        if ( !is_input ) continue;

        src.body = rewriteSlotReads( src.body, spec.slot, hybrid, cfg.env_geometry.level > 0 );
        if ( !hybrid && containsIdent( src.body, spec.slot ) )
            throw std::runtime_error( "envelope '" + spec.slot
                                      + "': device compute requires every read to use '" + spec.slot
                                      + "[...]' (a bare or member reference is not supported)" );
        if ( !hybrid )
            src.inputs.erase( std::remove_if( src.inputs.begin(), src.inputs.end(), is_slot ), src.inputs.end() );
        rewrote = true;
    }
    if ( rewrote ) {
        if ( cfg.env_geometry.level > 0 ) {
            const auto has_cells = []( const DeclaredMatrix& m ) { return m.name == kEnvelopeCellsBinding; };
            if ( !std::any_of( src.inputs.begin(), src.inputs.end(), has_cells ) )
                src.inputs.push_back( { kEnvelopeCellsBinding, { VectorType::Int32 }, false } );
        }
        const auto has_origin = []( const DeclaredMatrix& m ) { return m.name == kEnvelopeOriginBinding; };
        if ( !std::any_of( src.inputs.begin(), src.inputs.end(), has_origin ) )
            src.inputs.push_back( { kEnvelopeOriginBinding, { VectorType::Int32 }, false } );
        const auto has_t = []( const DeclaredScalar& s ) { return s.name == "t"; };
        if ( !std::any_of( src.scalars.begin(), src.scalars.end(), has_t ) )
            src.scalars.insert( src.scalars.begin(), { "t", { VectorType::Float64, VectorType::Float32 } } );
    }
    return prelude;
}

}
