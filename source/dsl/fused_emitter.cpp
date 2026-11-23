/**
 * @file fused_emitter.cpp
 * @brief Emits a fused RK kernel whose tile lives in groupshared memory.
 */

#include "dsl/fused_emitter.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "dsl/emitter.hpp"
#include "dsl/substitution.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief A Butcher weight or abscissa as a double-precision Slang literal.
 * The `lf` suffix is required: Slang treats an unsuffixed floating literal as fp32, so
 * `1.0/6.0` would round before the cast and quietly lose fp64.
 * @param[in] w [double] Weight or abscissa value.
 * @return [std::string] Literal with 17 significant digits and an `lf` suffix, always containing a decimal point or exponent.
 */
std::string weightLiteral( double w ) {
    std::ostringstream os;
    os.precision( 17 );
    os << w;
    std::string s = os.str();
    if ( s.find( '.' ) == std::string::npos && s.find( 'e' ) == std::string::npos
         && s.find( 'E' ) == std::string::npos )
        s += ".0";
    s += "lf";
    return s;
}

/**
 * @brief The real type a complex or real element resolves to, for the weight cast.
 * @param[in] t [VectorType] Complex or real element type.
 * @return [VectorType] Float32 for Complex32, Float64 for Complex64, and @p t unchanged otherwise.
 */
VectorType realOf( VectorType t ) {
    switch ( t ) {
        case VectorType::Complex32: return VectorType::Float32;
        case VectorType::Complex64: return VectorType::Float64;
        default: return t;
    }
}

/**
 * @brief Indents every line of @p text by @p spaces.
 * @param[in] text [const std::string&] Multi-line text; also valid for a single line.
 * @param[in] spaces [int] Number of spaces prepended to every line.
 * @return [std::string] Indented text, every line terminated by a newline.
 */
std::string indentBlock( const std::string& text, int spaces ) {
    const std::string pad( std::size_t( spaces ), ' ' );
    std::string out;
    out.reserve( text.size() + text.size() / 4 );
    std::size_t start = 0;
    while ( start <= text.size() ) {
        const std::size_t nl = text.find( '\n', start );
        const bool last = nl == std::string::npos;
        const std::size_t end = last ? text.size() : nl;
        out.append( pad );
        out.append( text, start, end - start );
        out.push_back( '\n' );
        if ( last ) break;
        start = end + 1;
    }
    return out;
}

/**
 * @brief Rewrites a state index expression into the tile-local frame.
 * @param[in] expr [const std::string&] Index expression text.
 * @return [std::string] Expression with `i`, `row_stride` and `stage_stride` replaced by their tile-local names.
 * @note Maps `i` to `phx_li`, `row_stride` to `phx_TW` and `stage_stride` to
 *       `phx_elems`, leaving comments, string literals and `.member` accesses untouched.
 */
std::string rewriteIndexTokens( const std::string& expr ) {
    std::string out;
    out.reserve( expr.size() + 8 );
    const std::size_t n = expr.size();
    std::size_t p = 0;
    bool member = false;
    while ( p < n ) {
        const char c = expr[p];
        if ( c == '/' && p + 1 < n && expr[p + 1] == '/' ) {
            const std::size_t nl = expr.find( '\n', p );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( expr, p, end - p );
            p = end;
            member = false;
            continue;
        }
        if ( c == '/' && p + 1 < n && expr[p + 1] == '*' ) {
            const std::size_t close = expr.find( "*/", p + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( expr, p, end - p );
            p = end;
            member = false;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t close = expr.find( c, p + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( expr, p, end - p );
            p = end;
            member = false;
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( static_cast<unsigned char>( expr[e] ) ) ) ++e;
            const std::string tok = expr.substr( p, e - p );
            if ( !member && tok == "i" ) out += "phx_li";
            else if ( !member && tok == "row_stride" ) out += "phx_TW";
            else if ( !member && tok == "stage_stride" ) out += "phx_elems";
            else out += tok;
            member = false;
            p = e;
            continue;
        }
        out.push_back( c );
        member = c == '.';
        ++p;
    }
    return out;
}

/**
 * @brief Index of the `]` matching the `[` at @p open, or npos when unbalanced.
 * @param[in] s [const std::string&] Text containing the bracket.
 * @param[in] open [std::size_t] Position of the opening `[` in @p s.
 * @return [std::size_t] Position of the matching `]`, or npos when unbalanced.
 */
std::size_t matchBracket( const std::string& s, std::size_t open ) {
    int depth = 0;
    for ( std::size_t p = open; p < s.size(); ++p ) {
        if ( s[p] == '[' ) ++depth;
        else if ( s[p] == ']' ) {
            if ( --depth == 0 ) return p;
        }
    }
    return std::string::npos;
}

/**
 * @brief Rewrites `in_<c>[...]` / `out_<c>[...]` reads into the stage's shared tiles.
 * The `in` tile is the pre-stage working state — `cur_<c>` for stage 1 and `x_<c>`
 * otherwise — and the `out` tile is the stage's K tile. The index expression is
 * remapped into the tile-local frame.
 * @param[in] body [const std::string&] Physics body using `in_<c>[...]` and `out_<c>[...]`.
 * @param[in] stage [int] 1-based RK stage number.
 * @param[in] components [const std::vector<std::string>&] State component names.
 * @return [std::string] Body with each accessor replaced by the stage's tile and its index remapped.
 */
std::string rewriteStateAccessors( const std::string& body, int stage,
                                   const std::vector<std::string>& components ) {
    std::map<std::string, std::string> accessor; ///< "in_psi" to its replacement head
    for ( const std::string& c : components ) {
        accessor["in_" + c] = ( stage == 1 ? "cur_" : "x_" ) + c;
        accessor["out_" + c] = "k" + std::to_string( stage ) + "_" + c;
    }

    std::string out;
    out.reserve( body.size() + 64 );
    const std::size_t n = body.size();
    std::size_t p = 0;
    while ( p < n ) {
        const char c = body[p];
        if ( c == '/' && p + 1 < n && body[p + 1] == '/' ) {
            const std::size_t nl = body.find( '\n', p );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( c == '/' && p + 1 < n && body[p + 1] == '*' ) {
            const std::size_t close = body.find( "*/", p + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t close = body.find( c, p + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
            const std::string tok = body.substr( p, e - p );
            const auto it = accessor.find( tok );
            std::size_t k = e;
            while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
            if ( it != accessor.end() && k < n && body[k] == '[' ) {
                const std::size_t close = matchBracket( body, k );
                if ( close != std::string::npos ) {
                    const std::string expr = body.substr( k + 1, close - k - 1 );
                    out += it->second;
                    out += "[";
                    out += rewriteIndexTokens( expr );
                    out += "]";
                    p = close + 1;
                    continue;
                }
            }
            out += tok;
            p = e;
            continue;
        }
        out.push_back( c );
        ++p;
    }
    return out;
}

/**
 * @brief Rewrites the summation hook's accessors for the fused kernel.
 * @param[in] body [const std::string&] Hook body using `in(<name>)` and `out(<name>)` accessors.
 * @param[in] target [const std::string&] Component the hook computes; the only legal `out(...)` target.
 * @throws std::runtime_error When an index bracket is unbalanced or the hook writes `out(<name>)` of a different component.
 * @return [std::string] Body with the accessors rewritten.
 * @note The target's own accessors bind to the groupshared result and current tiles at
 *       the tile-local index, while `in(<other>)` stays a global input read at the global
 *       padded index. Only statements assigning `out(<target>)` survive the slicer.
 */
std::string rewriteFusedHook( const std::string& body, const std::string& target ) {
    std::string out;
    out.reserve( body.size() + 32 );
    const std::size_t n = body.size();
    std::size_t p = 0;
    while ( p < n ) {
        const char c = body[p];
        if ( c == '/' && p + 1 < n && body[p + 1] == '/' ) {
            const std::size_t nl = body.find( '\n', p );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( c == '/' && p + 1 < n && body[p + 1] == '*' ) {
            const std::size_t close = body.find( "*/", p + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t close = body.find( c, p + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
            const std::string id = body.substr( p, e - p );
            if ( id == "in" || id == "out" ) {
                std::size_t k = e;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                if ( k < n && body[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                    const std::size_t m0 = k;
                    while ( k < n && Str::isIdentChar( static_cast<unsigned char>( body[k] ) ) ) ++k;
                    const std::string name = body.substr( m0, k - m0 );
                    std::size_t t = k;
                    while ( t < n && std::isspace( static_cast<unsigned char>( body[t] ) ) ) ++t;
                    if ( !name.empty() && t < n && body[t] == ')' ) {
                        std::size_t b = t + 1;
                        while ( b < n && std::isspace( static_cast<unsigned char>( body[b] ) ) ) ++b;
                        std::string bracket;
                        std::size_t after = b;
                        if ( b < n && body[b] == '[' ) {
                            const std::size_t close = matchBracket( body, b );
                            if ( close == std::string::npos )
                                throw std::runtime_error( "emitFusedSource: unbalanced hook index" );
                            bracket = body.substr( b, close - b + 1 );
                            after = close + 1;
                        }
                        if ( id == "out" ) {
                            if ( name != target )
                                throw std::runtime_error( "emitFusedSource: hook writes out(" + name
                                                          + ") but this component is " + target );
                            out += "x_" + target + "[phx_li]";
                        } else {
                            if ( name == target )
                                out += "cur_" + target + "[phx_li]";
                            else
                                out += "in_" + name + bracket;
                        }
                        p = after;
                        continue;
                    }
                }
            }
            out += id;
            p = e;
            continue;
        }
        out.push_back( c );
        ++p;
    }
    return out;
}

/**
 * @brief Builds the right-associative weighted sum of the K tiles.
 * @param[in] weights [const std::vector<double>&] Butcher weights, one per K tile.
 * @param[in] real_type [const std::string&] Real type name used for the weight cast.
 * @param[in] component [const std::string&] Component whose K tiles the weights multiply.
 * @return [std::string] Slang expression summing the nonzero weights times their K tiles.
 * @note Zero weights are skipped; with no weight the result is the exact zero
 *       `k1_<component> - k1_<component>`.
 */
std::string weightedSum( const std::vector<double>& weights, const std::string& real_type,
                         const std::string& component ) {
    std::vector<std::string> terms;
    for ( std::size_t j = 0; j < weights.size(); ++j ) {
        if ( weights[j] == 0.0 ) continue;
        terms.push_back( real_type + "(" + weightLiteral( weights[j] ) + ") * k"
                         + std::to_string( j + 1 ) + "_" + component + "[phx_li]" );
    }
    if ( terms.empty() ) return "k1_" + component + "[phx_li] - k1_" + component + "[phx_li]";
    std::string s = terms.back();
    for ( std::size_t t = terms.size() - 1; t-- > 0; )
        s = terms[t] + " + (" + s + ")";
    return s;
}

/**
 * @brief `base + dt * sum`, conjugated when @p complex_dt is set.
 * @param[in] base [const std::string&] Expression for the state the update starts from.
 * @param[in] sum [const std::string&] Expression for the weighted K sum.
 * @param[in] complex_dt [bool] When true the increment is applied as -i·dt through cmi_conjugate.
 * @return [std::string] Slang expression for the updated value.
 */
std::string dtUpdate( const std::string& base, const std::string& sum, bool complex_dt ) {
    if ( complex_dt ) return base + " + cmi_conjugate(dt * (" + sum + "))";
    return base + " + dt * (" + sum + ")";
}

/**
 * @brief A stage's region guard in tile-local and padded coordinates.
 * @param[in] lo [int] Smallest valid padded offset: the stage index, or index-1 for the
 *        one-ring-larger working region.
 * @param[in] tw [int] Tile width including halo.
 * @param[in] th [int] Tile height including halo.
 * @param[in] r0 [const char*] Slang expression for the padded row of the tile origin.
 * @param[in] c0 [const char*] Slang expression for the padded column of the tile origin.
 * @return [std::string] Slang boolean expression true for threads inside the stage's valid region.
 */
std::string regionGuard( int lo, int tw, int th, const char* r0, const char* c0 ) {
    const std::string L = std::to_string( lo );
    std::string g;
    g += "phx_sy >= " + L + " && phx_sy <= " + std::to_string( th - 1 - lo );
    g += " && phx_sx >= " + L + " && phx_sx <= " + std::to_string( tw - 1 - lo );
    g += " && (" + std::string( r0 ) + " + phx_sy) <= phx_P_r - 1 - " + L;
    g += " && (" + std::string( c0 ) + " + phx_sx) <= phx_P_c - 1 - " + L;
    return g;
}

/**
 * @brief Slang that rewrites the ghost cells of every stage input at the domain edge from its interior.
 * Mirrors the halo_sync wall rules cell for cell: an x ghost (corners included) is written from the nearest
 * interior row and its own axis' rule, a y ghost from its column; only interior cells are read, so the pass
 * needs no ordering among its threads. It runs after the stage input is formed and before the stencil reads it,
 * so the walls sit where the sequential path puts them and the wider ring the fused kernel evolves is overwritten.
 * @param[in] opts [const FusedOptions&] Wall rules and subgrid size.
 * @param[in] geo [const FusedGeometry&] Tile geometry; the halo is the ghost depth.
 * @param[in] names [const std::vector<std::string>&] Active state components, whose `x_<name>` tiles are filled.
 * @param[in] real_type [const std::string&] Slang scalar type the wall constants are spelled in.
 * @return [std::string] The fill loop followed by a barrier.
 */
std::string wallFill( const FusedOptions& opts, const FusedGeometry& geo, const std::vector<std::string>& names,
                      const std::string& real_type ) {
    const std::string H = std::to_string( geo.halo );
    const std::string NC = std::to_string( opts.subgrid_N_c );
    const std::string NR = std::to_string( opts.subgrid_N_r );
    const auto lit = [&]( double v ) { return real_type + "(" + weightLiteral( v ) + ")"; };
    const auto assign = [&]( const FusedWall& w, const std::string& x, const std::string& src ) {
        const std::string ref = "              var phx_ref = " + src + ";\n";
        if ( w.rule == 4 ) return ref + "              " + x + "[phx_cell] = phx_ref + " + lit( w.slope ) + " * (2 * phx_d - 1);\n";
        if ( w.rule == 3 ) return ref + "              " + x + "[phx_cell] = (phx_ref - phx_ref) + " + lit( w.value ) + ";\n";
        return ref + "              " + x + "[phx_cell] = phx_ref - phx_ref;\n";
    };
    std::string s;
    s += "for (int phx_cell = phx_tid; phx_cell < phx_elems; phx_cell += PHOENIX_BLOCK_SIZE)\n{\n";
    s += "    const int phx_gr = phx_r0 + phx_cell / phx_TW;\n";
    s += "    const int phx_gc = phx_c0 + phx_cell % phx_TW;\n";
    s += "    if (phx_gr < phx_P_r && phx_gc < phx_P_c)\n    {\n";
    s += "        const bool phx_xl = phx_gc < " + H + ";\n";
    s += "        const bool phx_xr = phx_gc >= " + H + " + " + NC + ";\n";
    s += "        const bool phx_yt = phx_gr < " + H + ";\n";
    s += "        const bool phx_yb = phx_gr >= " + H + " + " + NR + ";\n";
    s += "        if (phx_xl || phx_xr)\n        {\n";
    s += "            const int phx_rt = phx_yt ? " + H + " : (phx_yb ? " + H + " + " + NR + " - 1 : phx_gr);\n";
    s += std::string( "            const int phx_cm = " ) +
         ( opts.wall_x.rule == 4 ? "phx_xl ? 2 * " + H + " - 1 - phx_gc : 2 * (" + H + " + " + NC + ") - 1 - phx_gc"
                                 : "phx_xl ? " + H + " : " + H + " + " + NC + " - 1" ) + ";\n";
    s += "            const int phx_d = phx_xl ? " + H + " - phx_gc : phx_gc - (" + H + " + " + NC + ") + 1;\n";
    for ( const std::string& n : names )
        s += "            {\n" + assign( opts.wall_x, "x_" + n, "x_" + n + "[(phx_rt - phx_r0) * phx_TW + (phx_cm - phx_c0)]" ) + "            }\n";
    s += "        }\n        else if (phx_yt || phx_yb)\n        {\n";
    s += std::string( "            const int phx_rm = " ) +
         ( opts.wall_y.rule == 4 ? "phx_yt ? 2 * " + H + " - 1 - phx_gr : 2 * (" + H + " + " + NR + ") - 1 - phx_gr"
                                 : "phx_yt ? " + H + " : " + H + " + " + NR + " - 1" ) + ";\n";
    s += "            const int phx_d = phx_yt ? " + H + " - phx_gr : phx_gr - (" + H + " + " + NR + ") + 1;\n";
    for ( const std::string& n : names )
        s += "            {\n" + assign( opts.wall_y, "x_" + n, "x_" + n + "[(phx_rm - phx_r0) * phx_TW + (phx_gc - phx_c0)]" ) + "            }\n";
    s += "        }\n    }\n}\nGroupMemoryBarrierWithGroupSync();\n";
    return s;
}

}

FusedSpec emitFusedSource( const FusedOptions& opts ) {
    if ( opts.physics.empty() )
        throw std::runtime_error( "emitFusedSource: empty physics source" );
    if ( opts.plan.adaptive )
        throw std::runtime_error( "emitFusedSource: fused execution is fixed-step only" );
    if ( opts.halo < 1 )
        throw std::runtime_error( "emitFusedSource: halo must be >= 1" );
    if ( opts.stencil_radius < 1 )
        throw std::runtime_error( "emitFusedSource: stencil_radius must be >= 1" );
    if ( opts.tile_c < 1 || opts.tile_r < 1 )
        throw std::runtime_error( "emitFusedSource: tile must be >= 1x1" );

    std::map<int, double> w_of;                       ///< stage to abscissa
    std::map<int, std::vector<double>> row_of;        ///< stage i to the row for stage i+1
    std::vector<double> final_weights;
    int stages = 0;
    for ( const StageAction& a : opts.plan.actions ) {
        switch ( a.verb ) {
            case StageVerb::CalculateK:
                w_of[a.index] = a.w;
                stages = std::max( stages, a.index );
                break;
            case StageVerb::IntermediateSum:
                row_of[a.index] = a.weights;
                break;
            case StageVerb::FinalSum:
                final_weights = a.weights;
                break;
            case StageVerb::Error:
                throw std::runtime_error( "emitFusedSource: adaptive error verb in a fixed plan" );
        }
    }
    if ( stages < 1 || final_weights.empty() )
        throw std::runtime_error( "emitFusedSource: malformed fixed plan" );

    const int stencil_radius = opts.stencil_radius;
    if ( opts.halo < stages * stencil_radius )
        throw std::runtime_error( "emitFusedSource: halo " + std::to_string( opts.halo ) +
                                  " is smaller than stages*stencil_radius (" +
                                  std::to_string( stages * stencil_radius ) + ")" );

    const VectorType complex_sel = resolveType(
        opts.complex_types.empty() ? std::vector<VectorType>{ VectorType::Complex64, VectorType::Complex32 }
                                   : opts.complex_types,
        opts.ceiling );

    std::map<std::string, const FusedComponent*> supplied;
    for ( const FusedComponent& c : opts.components ) supplied[c.name] = &c;

    std::set<std::string> input_decls;
    for ( const DeclaredMatrix& m : opts.physics.inputs ) input_decls.insert( m.name );

    struct Active {
        std::string name;
        std::vector<VectorType> types;
        const SummationOptions* hook = nullptr;
    };
    std::vector<Active> active;
    for ( const DeclaredMatrix& out : opts.physics.outputs ) {
        if ( !Str::startsWith( out.name, "out_" ) ) continue;
        const std::string name = out.name.substr( 4 );
        const bool mentions = bodyMentions( opts.physics.body, opts.flags, "in_" + name )
                              || bodyMentions( opts.physics.body, opts.flags, "out_" + name );
        if ( !mentions ) continue;
        if ( !input_decls.count( "in_" + name ) )
            throw std::runtime_error( "emitFusedSource: state component '" + name
                                      + "' has no in() declaration" );
        Active a;
        a.name = name;
        a.types = out.types;
        const auto it = supplied.find( name );
        if ( it != supplied.end() && !it->second->hook.hook_body.empty() )
            a.hook = &it->second->hook;
        active.push_back( a );
    }
    if ( active.empty() )
        throw std::runtime_error( "emitFusedSource: no active state component" );

    std::vector<std::string> comp_names;
    for ( const Active& a : active ) comp_names.push_back( a.name );

    FusedGeometry geo;
    geo.halo = opts.halo;
    geo.stencil_radius = stencil_radius;
    geo.tile_c = opts.tile_c;
    geo.tile_r = opts.tile_r;
    geo.tw = opts.tile_c + 2 * opts.halo;
    geo.th = opts.tile_r + 2 * opts.halo;
    geo.stages = stages;
    geo.blocks_c = ( opts.subgrid_N_c + opts.tile_c - 1 ) / opts.tile_c;
    geo.blocks_r = ( opts.subgrid_N_r + opts.tile_r - 1 ) / opts.tile_r;
    const VectorType tile_type = resolveType( active.front().types, opts.ceiling );
    geo.shared_bytes = static_cast<long long>( active.size() )
                       * ( stages + 2 ) * geo.tw * geo.th
                       * static_cast<long long>( vectorTypeSize( tile_type ) );
    geo.fits = geo.shared_bytes <= opts.max_shared_bytes;

    DslSource src;

    std::set<std::string> scalar_names;
    for ( const DeclaredScalar& s : opts.physics.scalars ) {
        if ( s.name == "w" ) continue;
        if ( !scalar_names.insert( s.name ).second ) continue;
        src.scalars.push_back( s );
    }
    if ( scalar_names.insert( "dt" ).second ) {
        DeclaredScalar dt;
        dt.name = "dt";
        dt.types = opts.real_types;
        src.scalars.push_back( dt );
    }
    for ( const Active& a : active ) {
        if ( !a.hook ) continue;
        for ( const SummationHookBinding& s : a.hook->hook_scalars )
            if ( scalar_names.insert( s.name ).second )
                src.scalars.push_back( { s.name, s.types } );
    }

    std::set<std::string> input_names;
    const auto add_input = [&]( const std::string& name, const std::vector<VectorType>& types ) {
        if ( input_names.insert( name ).second ) src.inputs.push_back( { name, types, false } );
    };
    for ( const DeclaredMatrix& m : opts.physics.inputs ) {
        if ( Str::startsWith( m.name, "in_" ) ) {
            const std::string base = m.name.substr( 3 );
            if ( std::find( comp_names.begin(), comp_names.end(), base ) != comp_names.end() )
                add_input( m.name, m.types );
            continue;
        }
        add_input( m.name, m.types );
    }
    for ( const Active& a : active ) {
        if ( !a.hook ) continue;
        for ( const SummationHookBinding& m : a.hook->hook_inputs )
            add_input( m.name, m.types );
    }

    for ( const Active& a : active ) src.outputs.push_back( { "out_" + a.name, a.types, false } );

    const int tile_elems = geo.tw * geo.th;
    for ( const Active& a : active ) {
        src.shared.push_back( { "cur_" + a.name, a.types, tile_elems } );
        src.shared.push_back( { "x_" + a.name, a.types, tile_elems } );
        for ( int st = 1; st <= stages; ++st )
            src.shared.push_back( { "k" + std::to_string( st ) + "_" + a.name, a.types, tile_elems } );
    }

    const std::string real_type = slangElementType( realOf( tile_type ) );
    std::string body;

    body += "for (int phx_cell = phx_tid; phx_cell < phx_elems; phx_cell += PHOENIX_BLOCK_SIZE)\n{\n";
    body += "    const int phx_sy = phx_cell / phx_TW;\n";
    body += "    const int phx_sx = phx_cell % phx_TW;\n";
    body += "    const int phx_gr = phx_r0 + phx_sy;\n";
    body += "    const int phx_gc = phx_c0 + phx_sx;\n";
    body += "    const bool phx_ok = phx_gr < phx_P_r && phx_gc < phx_P_c;\n";
    for ( const Active& a : active )
        body += "    cur_" + a.name + "[phx_cell] = in_" + a.name
                + "[phx_ok ? (phx_row * phx_gr + phx_gc) : 0];\n";
    body += "}\nGroupMemoryBarrierWithGroupSync();\n";

    for ( int st = 1; st <= stages; ++st ) {
        if ( st >= 2 ) {
            body += "for (int phx_cell = phx_tid; phx_cell < phx_elems; phx_cell += PHOENIX_BLOCK_SIZE)\n{\n";
            body += "    const int phx_sy = phx_cell / phx_TW;\n";
            body += "    const int phx_sx = phx_cell % phx_TW;\n";
            body += "    const int phx_li = phx_cell;\n";
            body += "    if (" + regionGuard( ( st - 1 ) * stencil_radius, geo.tw, geo.th, "phx_r0", "phx_c0" ) + ")\n    {\n";
            for ( const Active& a : active ) {
                const std::string sum = weightedSum( row_of[st - 1], real_type, a.name );
                body += "        x_" + a.name + "[phx_cell] = "
                        + dtUpdate( "cur_" + a.name + "[phx_cell]", sum, opts.complex_dt ) + ";\n";
            }
            body += "    }\n}\nGroupMemoryBarrierWithGroupSync();\n";
        }

        if ( st >= 2 && opts.wall_x.rule >= 0 && opts.wall_y.rule >= 0 )
            body += wallFill( opts, geo, comp_names, real_type );

        const std::string rewritten = rewriteStateAccessors( opts.physics.body, st, comp_names );
        body += "for (int phx_cell = phx_tid; phx_cell < phx_elems; phx_cell += PHOENIX_BLOCK_SIZE)\n{\n";
        body += "    const int phx_sy = phx_cell / phx_TW;\n";
        body += "    const int phx_sx = phx_cell % phx_TW;\n";
        body += "    if (" + regionGuard( st * stencil_radius, geo.tw, geo.th, "phx_r0", "phx_c0" ) + ")\n    {\n";
        body += "        const int phx_li = phx_cell;\n";
        body += "        const int i = phx_row * (phx_r0 + phx_sy) + (phx_c0 + phx_sx);\n";
        body += "        var w = " + real_type + "(" + weightLiteral( w_of[st] ) + ");\n";
        body += indentBlock( rewritten, 8 );
        body += "    }\n}\nGroupMemoryBarrierWithGroupSync();\n";
    }

    const int final_lo = std::max( stages * stencil_radius, geo.halo );
    for ( const Active& a : active ) {
        body += "for (int phx_cell = phx_tid; phx_cell < phx_elems; phx_cell += PHOENIX_BLOCK_SIZE)\n{\n";
        body += "    const int phx_sy = phx_cell / phx_TW;\n";
        body += "    const int phx_sx = phx_cell % phx_TW;\n";
        body += "    if (" + regionGuard( final_lo, geo.tw, geo.th, "phx_r0", "phx_c0" ) + ")\n    {\n";
        body += "        const int phx_li = phx_cell;\n";
        body += "        const int i = phx_row * (phx_r0 + phx_sy) + (phx_c0 + phx_sx);\n";
        const std::string sum = weightedSum( final_weights, real_type, a.name );
        body += "        x_" + a.name + "[phx_li] = "
                + dtUpdate( "cur_" + a.name + "[phx_li]", sum, opts.complex_dt ) + ";\n";
        if ( a.hook ) {
            const std::string sliced = sliceSummationHook( a.hook->hook_body, a.name );
            if ( !sliced.empty() ) {
                double total = 0.0;
                for ( double v : final_weights ) total += v;
                body += "        var w_sum = " + real_type + "(" + weightLiteral( total ) + ");\n";
                body += indentBlock( rewriteFusedHook( sliced, a.name ), 8 );
            }
        }
        body += "        out_" + a.name + "[phx_row * (phx_r0 + phx_sy) + (phx_c0 + phx_sx)] = x_"
                + a.name + "[phx_li];\n";
        body += "    }\n}\n";
    }

    src.body = std::move( body );

    FusedSpec spec;
    spec.source = std::move( src );
    spec.geometry = geo;
    return spec;
}

}
