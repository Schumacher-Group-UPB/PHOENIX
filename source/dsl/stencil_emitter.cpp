/**
 * @file stencil_emitter.cpp
 * @brief Expands built-in stencil calls in a DSL body into explicit neighbour reads.
 */

#include "dsl/stencil_emitter.hpp"

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "misc/string_util.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief How a group of equivalent neighbours is grouped in the emitted text.
 */
enum class Symmetry {
    Single, ///< the centre cell
    PairX,  ///< (i - dj, i + dj) along the column axis
    PairY,  ///< (i - di*row_stride, i + di*row_stride)
    Quad,   ///< the four corners (+di,+dj), (-di,-dj), (+di,-dj), (-di,+dj)
};

/**
 * @brief One stencil coefficient group.
 *
 * Its weight is `(nx / dx) * one_over_dx2 + (ny / dy) * one_over_dy2`. The rationals are
 * kept as integer numerator and denominator so the emitted literals are exact small
 * integer ratios and stay precision-flexible.
 */
struct Group {
    int di = 0;              ///< row offset (y), >= 0
    int dj = 0;              ///< column offset (x), >= 0
    int nx = 0, dx = 1;      ///< x weight numerator / denominator
    int ny = 0, dy = 1;      ///< y weight numerator / denominator
    Symmetry symmetry = Symmetry::Single; ///< Layout of the neighbour reads this group sums.
    const char* scalar = nullptr; ///< use this built-in scalar instead of the rational weight
};

/**
 * @brief One concrete built-in stencil.
 */
struct Spec {
    const char* name = ""; ///< Full name, e.g. "derivative_stencil_2d_5cell".
    int radius = 1;          ///< max |offset| (halo rings the stencil consumes)
    int order = 2;           ///< formal order of accuracy
    bool mixed = false;      ///< 2D mixed derivative (special emitter)
    bool mixed_dydx = false; ///< mixed derivative grouping (y-then-x)
    std::vector<Group> groups; ///< Coefficient groups of the stencil; empty for mixed derivatives.
};

/**
 * @brief The built-in stencil table.
 * @return [const std::vector<Spec>&] Table of every concrete built-in stencil.
 */
const std::vector<Spec>& baseSpecs() {
    static const std::vector<Spec> specs = {
        { .name = "derivative_stencil_2d_5cell", .radius = 1, .order = 2,
          .groups = {
              { .di = 0, .dj = 0, .nx = -2, .dx = 1, .ny = -2, .dy = 1,
                .symmetry = Symmetry::Single, .scalar = "m2_over_dx2_p_dy2" },
              { .di = 1, .dj = 0, .nx = 0, .dx = 1, .ny = 1, .dy = 1,
                .symmetry = Symmetry::PairY },
              { .di = 0, .dj = 1, .nx = 1, .dx = 1, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
          } },

        { .name = "derivative_stencil_2d_9cell", .radius = 1, .order = 2,
          .groups = {
              { .di = 0, .dj = 0, .nx = -5, .dx = 3, .ny = -5, .dy = 3,
                .symmetry = Symmetry::Single },
              { .di = 0, .dj = 1, .nx = 5, .dx = 6, .ny = -1, .dy = 6,
                .symmetry = Symmetry::PairX },
              { .di = 1, .dj = 0, .nx = -1, .dx = 6, .ny = 5, .dy = 6,
                .symmetry = Symmetry::PairY },
              { .di = 1, .dj = 1, .nx = 1, .dx = 12, .ny = 1, .dy = 12,
                .symmetry = Symmetry::Quad },
          } },

        { .name = "derivative_stencil_2d_9cell_4th", .radius = 2, .order = 4,
          .groups = {
              { .di = 0, .dj = 0, .nx = -5, .dx = 2, .ny = -5, .dy = 2,
                .symmetry = Symmetry::Single },
              { .di = 0, .dj = 1, .nx = 4, .dx = 3, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
              { .di = 1, .dj = 0, .nx = 0, .dx = 1, .ny = 4, .dy = 3,
                .symmetry = Symmetry::PairY },
              { .di = 0, .dj = 2, .nx = -1, .dx = 12, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
              { .di = 2, .dj = 0, .nx = 0, .dx = 1, .ny = -1, .dy = 12,
                .symmetry = Symmetry::PairY },
          } },

        { .name = "derivative_stencil_1d_x_3cell", .radius = 1, .order = 2,
          .groups = {
              { .di = 0, .dj = 0, .nx = -2, .dx = 1, .ny = 0, .dy = 1,
                .symmetry = Symmetry::Single },
              { .di = 0, .dj = 1, .nx = 1, .dx = 1, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
          } },
        { .name = "derivative_stencil_1d_x_5cell", .radius = 2, .order = 4,
          .groups = {
              { .di = 0, .dj = 0, .nx = -5, .dx = 2, .ny = 0, .dy = 1,
                .symmetry = Symmetry::Single },
              { .di = 0, .dj = 1, .nx = 4, .dx = 3, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
              { .di = 0, .dj = 2, .nx = -1, .dx = 12, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
          } },
        { .name = "derivative_stencil_1d_y_3cell", .radius = 1, .order = 2,
          .groups = {
              { .di = 0, .dj = 0, .nx = 0, .dx = 1, .ny = -2, .dy = 1,
                .symmetry = Symmetry::Single },
              { .di = 1, .dj = 0, .nx = 0, .dx = 1, .ny = 1, .dy = 1,
                .symmetry = Symmetry::PairY },
          } },
        { .name = "derivative_stencil_1d_y_5cell", .radius = 2, .order = 4,
          .groups = {
              { .di = 0, .dj = 0, .nx = 0, .dx = 1, .ny = -5, .dy = 2,
                .symmetry = Symmetry::Single },
              { .di = 1, .dj = 0, .nx = 0, .dx = 1, .ny = 4, .dy = 3,
                .symmetry = Symmetry::PairY },
              { .di = 2, .dj = 0, .nx = 0, .dx = 1, .ny = -1, .dy = 12,
                .symmetry = Symmetry::PairY },
          } },

        { .name = "mixed_derivative_2d_dxdy", .radius = 1, .order = 2,
          .mixed = true, .mixed_dydx = false },
        { .name = "mixed_derivative_2d_dydx", .radius = 1, .order = 2,
          .mixed = true, .mixed_dydx = true },
    };
    return specs;
}

/**
 * @brief Finds the built-in spec called @p name, or null.
 * @param[in] name [const std::string&] Concrete stencil name.
 * @return [const Spec*] Matching entry, or null when @p name is not a concrete built-in.
 */
const Spec* findBase( const std::string& name ) {
    for ( const Spec& s : baseSpecs() )
        if ( name == s.name ) return &s;
    return nullptr;
}

/**
 * @brief Canonicalises a Hamiltonian selector.
 * @param[in] selector [const std::string&] Selector spelling to canonicalise.
 * @throws std::runtime_error When @p selector is not a recognised Hamiltonian selector.
 * @return [std::string] "5cell", "9cell" or "9cell4th".
 */
std::string canonicalSelectorOrThrow( const std::string& selector ) {
    const std::string c = canonicalHamiltonianStencil( selector );
    if ( c.empty() )
        throw std::runtime_error( "stencil emitter: unknown Hamiltonian selector '" + selector +
                                  "' (expected 5cell | 9cell | 9cell4th)" );
    return c;
}

/**
 * @brief The base-name suffix for a canonical @p selector.
 * @param[in] selector [const std::string&] Canonical selector.
 * @return [std::string] "_5cell", "_9cell" or "_9cell_4th".
 */
std::string baseSuffix( const std::string& selector ) {
    if ( selector == "5cell" ) return "_5cell";
    if ( selector == "9cell" ) return "_9cell";
    return "_9cell_4th";
}

/**
 * @brief The spec a call name resolves to, plus whether it carries a prefactor.
 */
struct Resolved {
    const Spec* spec = nullptr; ///< Resolved stencil, or null when the name is not a built-in.
    bool hamiltonian = false; ///< True when the call takes a trailing prefactor argument (`hamilton_2d*` names).
};

/**
 * @brief Resolves a call name to a base spec.
 * @param[in] name [const std::string&] Call name.
 * @param[in] selector [const std::string&] Runtime selection of the 2D Laplacian variant.
 * @return [Resolved] The spec and whether the call carries the Hamiltonian prefactor.
 * @note `hamilton_2d` and `hamiltonian_2d` are generic and expand through @p selector;
 *       `hamilton_2d_<s>` names a concrete Laplacian with the prefactor wrapper, and the
 *       concrete `derivative_stencil_*` names are exact.
 */
Resolved resolveSpec( const std::string& name, const std::string& selector ) {
    if ( const Spec* s = findBase( name ) ) return { s, false };

    if ( name == "derivative_stencil_2d" ) {
        const Spec* s = findBase( "derivative_stencil_2d" + baseSuffix( canonicalSelectorOrThrow( selector ) ) );
        return { s, false };
    }

    bool hamiltonian = false;
    std::string base = name;
    if ( Str::startsWith( base, "hamilton_2d" ) ) {
        hamiltonian = true;
        base = "derivative_stencil_2d" + base.substr( std::string( "hamilton_2d" ).size() );
    } else if ( Str::startsWith( base, "hamiltonian_2d" ) ) {
        hamiltonian = true;
        base = "derivative_stencil_2d" + base.substr( std::string( "hamiltonian_2d" ).size() );
    } else {
        return {};
    }

    if ( base == "derivative_stencil_2d" )
        base += baseSuffix( canonicalSelectorOrThrow( selector ) );

    const Spec* s = findBase( base );
    if ( !s ) return {};
    return { s, hamiltonian };
}

/**
 * @brief One coefficient term: `n/d * name`.
 * @param[in] n [int] Numerator.
 * @param[in] d [int] Denominator.
 * @param[in] name [const char*] Name of the scalar the ratio multiplies.
 * @return [std::string] Slang term, or an empty string when @p n is zero.
 */
std::string rationalTerm( int n, int d, const char* name ) {
    if ( n == 0 ) return {};
    std::string s;
    if ( n == 1 )
        s = name;
    else if ( n == -1 )
        s = std::string( "-" ) + name;
    else
        s = std::string( name ) + " * (" + std::to_string( n ) + ".0)";
    if ( d != 1 ) s += " / " + std::to_string( d ) + ".0";
    return s;
}

/**
 * @brief Weight expression for a group; adds the scalars it reads to @p scalars.
 * @param[in] g [const Group&] Group whose weight is built.
 * @param[in,out] scalars [std::set<std::string>&] Receives the names of the built-in scalars the expression reads.
 * @return [std::string] Slang weight expression.
 */
std::string weightExpr( const Group& g, std::set<std::string>& scalars ) {
    if ( g.scalar ) {
        scalars.insert( g.scalar );
        return g.scalar;
    }
    const std::string a = rationalTerm( g.nx, g.dx, "one_over_dx2" );
    const std::string b = rationalTerm( g.ny, g.dy, "one_over_dy2" );
    if ( g.nx != 0 ) scalars.insert( "one_over_dx2" );
    if ( g.ny != 0 ) scalars.insert( "one_over_dy2" );
    if ( a.empty() ) return b;
    if ( b.empty() ) return a;
    if ( b[0] == '-' ) return "(" + a + " - " + b.substr( 1 ) + ")";
    return "(" + a + " + " + b + ")";
}

/**
 * @brief ` + <k> * row_stride` / ` - <k> * row_stride` / "" for k == 0.
 * @param[in] di [int] Row offset in rows; the sign selects the operator.
 * @return [std::string] Text to append to an index, empty when @p di is zero.
 */
std::string rowOffset( int di ) {
    if ( di == 0 ) return {};
    const int mag = di < 0 ? -di : di;
    const std::string text = mag == 1 ? "row_stride" : std::to_string( mag ) + " * row_stride";
    return ( di > 0 ? " + " : " - " ) + text;
}

/**
 * @brief ` + <k>` / ` - <k>` / "" for k == 0.
 * @param[in] dj [int] Column offset.
 * @return [std::string] Text to append to an index, empty when @p dj is zero.
 */
std::string colOffset( int dj ) {
    if ( dj == 0 ) return {};
    return ( dj > 0 ? " + " : " - " ) + std::to_string( dj < 0 ? -dj : dj );
}

/**
 * @brief One indexed cell read: `buf[idx + row offset + column offset]`.
 * @param[in] buf [const std::string&] Buffer name.
 * @param[in] idx [const std::string&] Centre index expression.
 * @param[in] di [int] Row offset.
 * @param[in] dj [int] Column offset.
 * @return [std::string] Slang read expression.
 */
std::string cell( const std::string& buf, const std::string& idx, int di, int dj ) {
    return buf + "[" + idx + rowOffset( di ) + colOffset( dj ) + "]";
}

/**
 * @brief The neighbour expression a group multiplies by its weight.
 * @param[in] buf [const std::string&] Buffer name.
 * @param[in] idx [const std::string&] Centre index expression.
 * @param[in] g [const Group&] Group describing the neighbour pattern.
 * @return [std::string] Slang expression, summing mirrored neighbours with cadd for paired and quad groups.
 */
std::string neighbourExpr( const std::string& buf, const std::string& idx, const Group& g ) {
    switch ( g.symmetry ) {
        case Symmetry::Single:
            return cell( buf, idx, 0, 0 );
        case Symmetry::PairX:
            return "cadd(" + cell( buf, idx, 0, g.dj ) + ", " + cell( buf, idx, 0, -g.dj ) + ")";
        case Symmetry::PairY:
            return "cadd(" + cell( buf, idx, g.di, 0 ) + ", " + cell( buf, idx, -g.di, 0 ) + ")";
        case Symmetry::Quad:
            return "cadd(cadd(" + cell( buf, idx, g.di, g.dj ) + ", " + cell( buf, idx, -g.di, -g.dj ) +
                   "), cadd(" + cell( buf, idx, g.di, -g.dj ) + ", " + cell( buf, idx, -g.di, g.dj ) + "))";
    }
    return {};
}

/**
 * @brief The 2D Laplacian expression for a concrete spec.
 * @param[in] spec [const Spec&] Concrete Laplacian stencil.
 * @param[in] buf [const std::string&] Buffer name.
 * @param[in] idx [const std::string&] Centre index expression.
 * @param[in,out] scalars [std::set<std::string>&] Receives the built-in scalars the expression reads.
 * @return [std::string] Slang expression summing every group's weighted neighbours.
 */
std::string laplacianExpr( const Spec& spec, const std::string& buf, const std::string& idx,
                           std::set<std::string>& scalars ) {
    std::string expr;
    for ( const Group& g : spec.groups ) {
        const std::string term =
            "cmul_scalar(" + neighbourExpr( buf, idx, g ) + ", " + weightExpr( g, scalars ) + ")";
        expr = expr.empty() ? term : "cadd(" + expr + ", " + term + ")";
    }
    return expr;
}

/**
 * @brief The mixed-derivative expression; adds dx/dy to @p scalars.
 * @param[in] spec [const Spec&] Mixed-derivative stencil; mixed_dydx selects the sign pattern.
 * @param[in] buf [const std::string&] Buffer name.
 * @param[in] idx [const std::string&] Centre index expression.
 * @param[in,out] scalars [std::set<std::string>&] Receives "dx" and "dy".
 * @return [std::string] Slang expression for the four-corner difference divided by 4·dx·dy.
 */
std::string mixedExpr( const Spec& spec, const std::string& buf, const std::string& idx,
                       std::set<std::string>& scalars ) {
    scalars.insert( "dx" );
    scalars.insert( "dy" );
    const std::string a = cell( buf, idx, 1, 1 );
    const std::string b = cell( buf, idx, 1, -1 );
    const std::string c = cell( buf, idx, -1, 1 );
    const std::string d = cell( buf, idx, -1, -1 );
    std::string diff;
    if ( spec.mixed_dydx )
        diff = "csub(csub(cadd(" + a + ", " + d + "), " + c + "), " + b + ")";
    else
        diff = "csub(csub(cadd(" + a + ", " + d + "), " + b + "), " + c + ")";
    return "cdiv_scalar(" + diff + ", 4.0 * dx * dy)";
}

/**
 * @brief Splits a call's argument list on top-level commas.
 * @param[in] inside [const std::string&] Text between a call's parentheses.
 * @return [std::vector<std::string>] Trimmed arguments; commas inside parentheses, brackets, braces or quotes do not split, and a trailing empty argument is dropped.
 */
std::vector<std::string> splitArguments( const std::string& inside ) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    char quote = 0;
    for ( std::size_t i = 0; i < inside.size(); ++i ) {
        const char c = inside[i];
        if ( quote ) {
            cur.push_back( c );
            if ( c == quote && ( i == 0 || inside[i - 1] != '\\' ) ) quote = 0;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            quote = c;
            cur.push_back( c );
            continue;
        }
        if ( c == '(' || c == '[' || c == '{' ) ++depth;
        else if ( c == ')' || c == ']' || c == '}' ) --depth;
        if ( c == ',' && depth == 0 ) {
            out.push_back( Str::trim( cur ) );
            cur.clear();
            continue;
        }
        cur.push_back( c );
    }
    const std::string last = Str::trim( cur );
    if ( !last.empty() ) out.push_back( last );
    return out;
}

template <typename F>
/**
 * @brief Walks @p body, calling @p onCall for every built-in stencil call.
 * @tparam F Callback type invoked per call.
 * @param[in] body [const std::string&] Body to scan.
 * @param[in] selector [const std::string&] Selector resolving the generic 2D Laplacian names.
 * @param[in] onCall [F&&] Receives the call name, its resolved spec and its trimmed arguments,
 *        and returns the replacement expression; empty leaves the call untouched.
 * @return [std::string] Body with each call replaced by the non-empty callback result.
 * @note Comments, string and char literals and `.member` accesses are skipped, the same
 *       rule rewriteKernelAccessors() follows.
 */
std::string scanBody( const std::string& body, const std::string& selector, F&& onCall ) {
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
            const char q = c;
            const std::size_t close = body.find( q, p + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
            const std::string name = body.substr( p, e - p );
            const Resolved r = isStencilFunction( name ) ? resolveSpec( name, selector ) : Resolved{};
            if ( r.spec ) {
                std::size_t k = e;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                if ( k < n && body[k] == '(' ) {
                    int depth = 0;
                    std::size_t close = std::string::npos;
                    for ( std::size_t q = k; q < n; ++q ) {
                        if ( body[q] == '(' ) ++depth;
                        else if ( body[q] == ')' && --depth == 0 ) { close = q; break; }
                    }
                    if ( close != std::string::npos ) {
                        const std::string replaced =
                            onCall( name, r, splitArguments( body.substr( k + 1, close - k - 1 ) ) );
                        if ( !replaced.empty() ) {
                            out += replaced;
                            p = close + 1;
                            continue;
                        }
                    }
                }
            }
            out.append( body, p, e - p );
            p = e;
            continue;
        }
        out.push_back( c );
        ++p;
    }
    return out;
}

/**
 * @brief Requires exactly @p want arguments.
 * @param[in] name [const std::string&] Call name used in the error message.
 * @param[in] args [const std::vector<std::string>&] Parsed call arguments.
 * @param[in] want [std::size_t] Required argument count.
 * @param[in] signature [const char*] The expected call shape, quoted in the error.
 * @throws std::runtime_error When the argument count differs from @p want.
 */
void requireArity( const std::string& name, const std::vector<std::string>& args, std::size_t want,
                   const char* signature ) {
    if ( args.size() != want )
        throw std::runtime_error( "stencil emitter: '" + name + "' expects " + std::to_string( want ) +
                                  " argument(s): " + signature );
}

/**
 * @brief Requires a buffer name followed by a non-empty index argument.
 * @param[in] name [const std::string&] Call name used in the error message.
 * @param[in] args [const std::vector<std::string>&] Parsed call arguments.
 * @throws std::runtime_error When the first argument is not an identifier or the index argument is missing or empty.
 */
void requireBufferAndIndex( const std::string& name, const std::vector<std::string>& args ) {
    if ( args.empty() || !Str::isIdentifier( args[0] ) )
        throw std::runtime_error( "stencil emitter: '" + name +
                                  "': the first argument must be a matrix/buffer name (e.g. in(psi))" );
    if ( args.size() < 2 || args[1].empty() )
        throw std::runtime_error( "stencil emitter: '" + name + "': missing the cell index argument" );
}

}

const std::vector<std::string>& hamiltonianStencilNames() {
    static const std::vector<std::string> names = { "5cell", "9cell", "9cell4th" };
    return names;
}

std::string canonicalHamiltonianStencil( const std::string& name ) {
    const std::string s = Str::toLower( name );
    if ( s == "5cell" || s == "5" || s == "5point" ) return "5cell";
    if ( s == "9cell" || s == "9" || s == "9point" ) return "9cell";
    if ( s == "9cell4th" || s == "9cell_4th" || s == "9cell4" || s == "9cell-4th" ) return "9cell4th";
    return {};
}

bool isHamiltonianStencilName( const std::string& name ) {
    return !canonicalHamiltonianStencil( name ).empty();
}

bool isStencilFunction( const std::string& name ) {
    if ( name.empty() ) return false;
    if ( findBase( name ) ) return true;
    if ( name == "derivative_stencil_2d" ) return true;
    return Str::startsWith( name, "hamilton_2d" ) || Str::startsWith( name, "hamiltonian_2d" );
}

int stencilRadius( const std::string& name ) {
    if ( const Spec* s = findBase( name ) ) return s->radius;
    if ( name == "derivative_stencil_2d" || Str::startsWith( name, "hamilton_2d" ) ||
         Str::startsWith( name, "hamiltonian_2d" ) )
        return 2;
    return 0;
}

StencilExpansion expandStencilCalls( const std::string& body, const std::string& hamiltonian_stencil ) {
    canonicalSelectorOrThrow( hamiltonian_stencil );

    std::set<std::string> scalars;
    StencilExpansion out;
    out.body = scanBody(
        body, hamiltonian_stencil,
        [&]( const std::string& name, const Resolved& r, const std::vector<std::string>& args ) -> std::string {
            const std::string expr = [&]() -> std::string {
                if ( r.spec->mixed ) {
                    requireArity( name, args, 2, "(buffer, index)" );
                    requireBufferAndIndex( name, args );
                    return mixedExpr( *r.spec, args[0], args[1], scalars );
                }
                const std::size_t want = r.hamiltonian ? 3 : 2;
                requireArity( name, args, want, r.hamiltonian ? "(buffer, index, prefactor)"
                                                              : "(buffer, index)" );
                requireBufferAndIndex( name, args );
                const std::string lap = laplacianExpr( *r.spec, args[0], args[1], scalars );
                if ( !r.hamiltonian ) return lap;
                if ( args[2].empty() )
                    throw std::runtime_error( "stencil emitter: '" + name + "': empty prefactor" );
                return "cmul_scalar(" + lap + ", " + args[2] + ")";
            }();
            return "(" + expr + ")";
        } );
    out.scalars.assign( scalars.begin(), scalars.end() );
    return out;
}

int maxStencilRadius( const std::string& body, const std::string& hamiltonian_stencil ) {
    canonicalSelectorOrThrow( hamiltonian_stencil );
    int radius = 0;
    (void)scanBody(
        body, hamiltonian_stencil,
        [&]( const std::string&, const Resolved& r, const std::vector<std::string>& ) -> std::string {
            radius = std::max( radius, r.spec->radius );
            return {};
        } );
    return radius;
}

bool usesStencilFunction( const std::string& body ) {
    bool used = false;
    (void)scanBody( body, "5cell",
                    [&]( const std::string&, const Resolved&, const std::vector<std::string>& ) -> std::string {
                        used = true;
                        return {};
                    } );
    return used;
}

std::string zeroStencilCalls( const std::string& body, const std::string& hamiltonian_stencil ) {
    canonicalSelectorOrThrow( hamiltonian_stencil );

    return scanBody(
        body, hamiltonian_stencil,
        [&]( const std::string& name, const Resolved& r, const std::vector<std::string>& args ) -> std::string {
            if ( r.spec->mixed ) {
                requireArity( name, args, 2, "(buffer, index)" );
            } else {
                requireArity( name, args, r.hamiltonian ? 3 : 2,
                              r.hamiltonian ? "(buffer, index, prefactor)" : "(buffer, index)" );
            }
            requireBufferAndIndex( name, args );
            const std::string& buf = args[0];
            const std::string idx = args[1].empty() ? std::string( "i" ) : args[1];
            return "(" + buf + "[" + idx + "] - " + buf + "[" + idx + "])";
        } );
}

std::string zeroNeighbourReads( const std::string& body, const std::vector<std::string>& names ) {
    std::set<std::string> wanted( names.begin(), names.end() );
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
            const char q = c;
            const std::size_t close = body.find( q, p + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, p, end - p );
            p = end;
            continue;
        }
        if ( c == '.' ) {
            out.push_back( c );
            ++p;
            if ( p < n && Str::isIdentStart( static_cast<unsigned char>( body[p] ) ) ) {
                std::size_t e = p + 1;
                while ( e < n && Str::isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
                out.append( body, p, e - p );
                p = e;
            }
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && Str::isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
            const std::string name = body.substr( p, e - p );
            if ( wanted.count( name ) ) {
                std::size_t k = e;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                if ( k < n && body[k] == '[' ) {
                    int depth = 0;
                    std::size_t close = std::string::npos;
                    for ( std::size_t q = k; q < n; ++q ) {
                        if ( body[q] == '[' ) ++depth;
                        else if ( body[q] == ']' && --depth == 0 ) { close = q; break; }
                    }
                    if ( close != std::string::npos ) {
                        const std::string idx = Str::trim( body.substr( k + 1, close - k - 1 ) );
                        if ( idx != "i" ) {
                            out += "(" + name + "[i] - " + name + "[i])";
                            p = close + 1;
                            continue;
                        }
                    }
                }
            }
            out.append( body, p, e - p );
            p = e;
            continue;
        }
        out.push_back( c );
        ++p;
    }
    return out;
}

}
