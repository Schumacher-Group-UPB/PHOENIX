#include "dsl/stencil_emitter.hpp"

#include <algorithm>
#include <cctype>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHOENIX::DSL {

namespace {

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/** @brief How a group of equivalent neighbours is grouped in the emitted text. */
enum class Symmetry {
    Single, ///< the centre cell
    PairX,  ///< (i - dj, i + dj) along the column axis
    PairY,  ///< (i - di*row_stride, i + di*row_stride)
    Quad,   ///< the four corners (+di,+dj), (-di,-dj), (+di,-dj), (-di,+dj)
};

/**
 * @brief One stencil coefficient group.
 *
 * The weight of every cell in the group is
 * @code
 *   ( nx / dx_num ) * one_over_dx2 + ( ny / dy_num ) * one_over_dy2
 * @endcode
 * with the rationals kept as integers so the emitted literals are exact small
 * integer ratios (precision-flexible: `2.0 * one_over_dx2 / 3.0` stays fp32 on
 * an fp32 run and fp64 on an fp64 run).
 */
struct Group {
    int di = 0;              ///< row offset (y), >= 0
    int dj = 0;              ///< column offset (x), >= 0
    int nx = 0, dx = 1;      ///< x weight numerator / denominator
    int ny = 0, dy = 1;      ///< y weight numerator / denominator
    Symmetry symmetry = Symmetry::Single;
    const char* scalar = nullptr; ///< use this built-in scalar instead of the rational weight
};

/** @brief One concrete built-in stencil. */
struct Spec {
    const char* name = "";
    int radius = 1;          ///< max |offset| (halo rings the stencil consumes)
    int order = 2;           ///< formal order of accuracy
    bool mixed = false;      ///< 2D mixed derivative (special emitter)
    bool mixed_dydx = false; ///< mixed derivative grouping (y-then-x)
    std::vector<Group> groups;
};

const std::vector<Spec>& baseSpecs() {
    static const std::vector<Spec> specs = {
        // ---- 2D Laplacians -------------------------------------------------
        // 5-point cross. Centre via the pre-existing composed scalar so a
        // migrated body is textually identical to the historical inline code.
        { .name = "derivative_stencil_2d_5cell", .radius = 1, .order = 2,
          .groups = {
              { .di = 0, .dj = 0, .nx = -2, .dx = 1, .ny = -2, .dy = 1,
                .symmetry = Symmetry::Single, .scalar = "m2_over_dx2_p_dy2" },
              { .di = 1, .dj = 0, .nx = 0, .dx = 1, .ny = 1, .dy = 1,
                .symmetry = Symmetry::PairY },
              { .di = 0, .dj = 1, .nx = 1, .dx = 1, .ny = 0, .dy = 1,
                .symmetry = Symmetry::PairX },
          } },

        // 3x3 isotropic 9-point: (5A-B)/6 on x, (5B-A)/6 on y, (A+B)/12 on
        // the corners, -(5/3)(A+B) on the centre. Second order (the symbol's
        // leading error is h^2/12 * k^4), but isotropic on a square grid.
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

        // 9-cell "plus", fourth order: the 5-point 1D formula applied per
        // axis (5 + 5 - 1 = 9 cells). Radius 2.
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

        // ---- 1D second derivatives (true d2/dx2 or d2/dy2) -----------------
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

        // ---- 2D mixed derivative (radius 1) --------------------------------
        // (u_++ + u_-- - u_+- - u_-+) / (4 dx dy), grouped x-then-y (dxdy) or
        // y-then-x (dydx). The two are algebraically identical; the grouping
        // lets a body reproduce a specific floating-point op order.
        { .name = "mixed_derivative_2d_dxdy", .radius = 1, .order = 2,
          .mixed = true, .mixed_dydx = false },
        { .name = "mixed_derivative_2d_dydx", .radius = 1, .order = 2,
          .mixed = true, .mixed_dydx = true },
    };
    return specs;
}

const Spec* findBase( const std::string& name ) {
    for ( const Spec& s : baseSpecs() )
        if ( name == s.name ) return &s;
    return nullptr;
}

bool startsWith( const std::string& s, const std::string& p ) {
    return s.size() >= p.size() && s.compare( 0, p.size(), p ) == 0;
}

std::string canonicalSelectorOrThrow( const std::string& selector ) {
    const std::string c = canonicalHamiltonianStencil( selector );
    if ( c.empty() )
        throw std::runtime_error( "stencil emitter: unknown Hamiltonian selector '" + selector +
                                  "' (expected 5cell | 9cell | 9cell4th)" );
    return c;
}

std::string baseSuffix( const std::string& selector ) {
    if ( selector == "5cell" ) return "_5cell";
    if ( selector == "9cell" ) return "_9cell";
    return "_9cell_4th";
}

struct Resolved {
    const Spec* spec = nullptr;
    bool hamiltonian = false;
};

/**
 * @brief Resolve a call name to a base spec.
 *
 * `hamilton_2d` / `hamiltonian_2d` (generic) -> the selected 2D Laplacian with
 * `hamiltonian = true`; `hamilton_2d_<s>` -> the same concrete Laplacian with
 * the prefactor wrapper. Concrete `derivative_stencil_*` names are exact.
 */
Resolved resolveSpec( const std::string& name, const std::string& selector ) {
    if ( const Spec* s = findBase( name ) ) return { s, false };

    // Generic Laplacian: expanded through the runtime selector.
    if ( name == "derivative_stencil_2d" ) {
        const Spec* s = findBase( "derivative_stencil_2d" + baseSuffix( canonicalSelectorOrThrow( selector ) ) );
        return { s, false };
    }

    bool hamiltonian = false;
    std::string base = name;
    if ( startsWith( base, "hamilton_2d" ) ) {
        hamiltonian = true;
        base = "derivative_stencil_2d" + base.substr( std::string( "hamilton_2d" ).size() );
    } else if ( startsWith( base, "hamiltonian_2d" ) ) {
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

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

std::string trim( const std::string& s ) {
    const std::size_t a = s.find_first_not_of( " \t\r\n" );
    if ( a == std::string::npos ) return {};
    const std::size_t b = s.find_last_not_of( " \t\r\n" );
    return s.substr( a, b - a + 1 );
}

bool isIdentifier( const std::string& s ) {
    if ( s.empty() ) return false;
    if ( !( std::isalpha( static_cast<unsigned char>( s[0] ) ) || s[0] == '_' ) ) return false;
    for ( unsigned char c : s )
        if ( !( std::isalnum( c ) || c == '_' ) ) return false;
    return true;
}

bool isIdentStart( unsigned char c ) { return std::isalpha( c ) || c == '_'; }
bool isIdentChar( unsigned char c ) { return std::isalnum( c ) || c == '_'; }

/** @brief One coefficient term: `n/d * name`. */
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

/** @brief Weight expression for a group; adds the scalars it reads to @p scalars. */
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

/** @brief ` + <k> * row_stride` / ` - <k> * row_stride` / "" for k == 0. */
std::string rowOffset( int di ) {
    if ( di == 0 ) return {};
    const int mag = di < 0 ? -di : di;
    const std::string text = mag == 1 ? "row_stride" : std::to_string( mag ) + " * row_stride";
    return ( di > 0 ? " + " : " - " ) + text;
}

/** @brief ` + <k>` / ` - <k>` / "" for k == 0. */
std::string colOffset( int dj ) {
    if ( dj == 0 ) return {};
    return ( dj > 0 ? " + " : " - " ) + std::to_string( dj < 0 ? -dj : dj );
}

std::string cell( const std::string& buf, const std::string& idx, int di, int dj ) {
    return buf + "[" + idx + rowOffset( di ) + colOffset( dj ) + "]";
}

/** @brief The neighbour expression a group multiplies by its weight. */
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

/** @brief The 2D Laplacian expression for a concrete spec. */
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

/** @brief The mixed-derivative expression; adds dx/dy to @p scalars. */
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

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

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
            out.push_back( trim( cur ) );
            cur.clear();
            continue;
        }
        cur.push_back( c );
    }
    const std::string last = trim( cur );
    if ( !last.empty() ) out.push_back( last );
    return out;
}

// ---------------------------------------------------------------------------
// Body scanner
// ---------------------------------------------------------------------------

/**
 * @brief Walk a body, calling @p onCall for every built-in stencil call.
 *
 * The callback receives the call name and its trimmed arguments, and returns
 * the replacement expression (empty means "leave the call untouched"). Comments,
 * string/char literals and `.member` accesses are skipped, exactly like
 * rewriteKernelAccessors().
 */
template <typename F>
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
        if ( isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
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

void requireArity( const std::string& name, const std::vector<std::string>& args, std::size_t want,
                   const char* signature ) {
    if ( args.size() != want )
        throw std::runtime_error( "stencil emitter: '" + name + "' expects " + std::to_string( want ) +
                                  " argument(s): " + signature );
}

void requireBufferAndIndex( const std::string& name, const std::vector<std::string>& args ) {
    if ( args.empty() || !isIdentifier( args[0] ) )
        throw std::runtime_error( "stencil emitter: '" + name +
                                  "': the first argument must be a matrix/buffer name (e.g. in(psi))" );
    if ( args.size() < 2 || args[1].empty() )
        throw std::runtime_error( "stencil emitter: '" + name + "': missing the cell index argument" );
}

} // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const std::vector<std::string>& hamiltonianStencilNames() {
    static const std::vector<std::string> names = { "5cell", "9cell", "9cell4th" };
    return names;
}

std::string canonicalHamiltonianStencil( const std::string& name ) {
    std::string s = name;
    for ( char& c : s ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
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
    return startsWith( name, "hamilton_2d" ) || startsWith( name, "hamiltonian_2d" );
}

int stencilRadius( const std::string& name ) {
    if ( const Spec* s = findBase( name ) ) return s->radius;
    // A generic name selects one of the 2D variants; report the largest radius
    // so callers that only need a conservative bound stay correct.
    if ( name == "derivative_stencil_2d" || startsWith( name, "hamilton_2d" ) ||
         startsWith( name, "hamiltonian_2d" ) )
        return 2;
    return 0;
}

StencilExpansion expandStencilCalls( const std::string& body, const std::string& hamiltonian_stencil ) {
    // Validate the selector even when the body has no generic call: a typo in
    // --solver hamilton should fail loudly, not silently select the default.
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
    // Validate the selector even when the body has no generic call: a typo in
    // --solver hamilton should fail loudly, not silently select the default.
    canonicalSelectorOrThrow( hamiltonian_stencil );

    return scanBody(
        body, hamiltonian_stencil,
        [&]( const std::string& name, const Resolved& r, const std::vector<std::string>& args ) -> std::string {
            // Same arity/argument checks as the real expansion, so a malformed
            // call fails identically in both modes.
            if ( r.spec->mixed ) {
                requireArity( name, args, 2, "(buffer, index)" );
            } else {
                requireArity( name, args, r.hamiltonian ? 3 : 2,
                              r.hamiltonian ? "(buffer, index, prefactor)" : "(buffer, index)" );
            }
            requireBufferAndIndex( name, args );
            const std::string& buf = args[0];
            const std::string idx = args[1].empty() ? std::string( "i" ) : args[1];
            // A complex zero of the buffer's own element type: no neighbour
            // read, no precision-typed literal.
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
        // A `.member` access is never a buffer read: copy the dot and the member
        // name verbatim so a member named like a buffer is not rewritten.
        if ( c == '.' ) {
            out.push_back( c );
            ++p;
            if ( p < n && isIdentStart( static_cast<unsigned char>( body[p] ) ) ) {
                std::size_t e = p + 1;
                while ( e < n && isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
                out.append( body, p, e - p );
                p = e;
            }
            continue;
        }
        if ( isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t e = p + 1;
            while ( e < n && isIdentChar( static_cast<unsigned char>( body[e] ) ) ) ++e;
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
                        const std::string idx = trim( body.substr( k + 1, close - k - 1 ) );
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

} // namespace PHOENIX::DSL
