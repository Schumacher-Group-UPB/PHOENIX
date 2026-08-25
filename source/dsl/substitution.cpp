// Substitution pass (include/dsl/substitution.hpp).
// Precision resolution, name->vector-index assignment, and the textually safe
// body rewrite (vector-loads / textual bake).

#include "dsl/substitution.hpp"

#include <cctype>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <cstddef>

namespace PHOENIX::DSL {

namespace {

int ceilingRank( PrecisionCeiling c ) {
    switch ( c ) {
        case PrecisionCeiling::FP16: return 0;
        case PrecisionCeiling::FP32: return 1;
        case PrecisionCeiling::FP64: return 2;
    }
    return 2;
}

bool isInt( VectorType t ) { return t == VectorType::Int32 || t == VectorType::Int64; }

bool isIdentifierChar( unsigned char c ) { return std::isalnum( c ) || c == '_'; }

// A hand-written scanner over the body that skips comments, string literals and
// `.`-member accesses, replacing only full standalone identifier tokens that
// match an unbaked scalar name.
std::string rewriteBody( const std::string& body,
                         const std::unordered_map<std::string, Binding>& scalars ) {
    std::string out;
    out.reserve( body.size() + 64 );

    const std::size_t n = body.size();
    std::size_t p = 0;
    bool member_access = false; // previous non-space char was '.'

    while ( p < n ) {
        const char c = body[p];

        // Line comment.
        if ( c == '/' && p + 1 < n && body[p + 1] == '/' ) {
            const std::size_t nl = body.find( '\n', p );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( body, p, end - p );
            member_access = false;
            p = end;
            continue;
        }
        // Block comment.
        if ( c == '/' && p + 1 < n && body[p + 1] == '*' ) {
            const std::size_t close = body.find( "*/", p + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( body, p, end - p );
            member_access = false;
            p = end;
            continue;
        }
        // String / character literal.
        if ( c == '"' || c == '\'' ) {
            const char q = c;
            const std::size_t end = body.find( q, p + 1 );
            const std::size_t stop = end == std::string::npos ? n : end + 1;
            out.append( body, p, stop - p );
            member_access = false;
            p = stop;
            continue;
        }
        // Identifier token.
        if ( std::isalpha( static_cast<unsigned char>( c ) ) || c == '_' ) {
            std::size_t end = p + 1;
            while ( end < n && isIdentifierChar( static_cast<unsigned char>( body[end] ) ) ) ++end;
            const std::string tok = body.substr( p, end - p );

            const auto it = scalars.find( tok );
            if ( !member_access && it != scalars.end() && !it->second.baked_value.empty() ) {
                // Baked scalar: name resolves via a #define; leave it as-is.
                out.append( tok );
            } else if ( !member_access && it != scalars.end() ) {
                out.append( "arguments." ).append( vectorMemberName( it->second.selected ) )
                    .append( "[" ).append( std::to_string( it->second.index ) ).append( "]" );
            } else {
                out.append( tok );
            }
            member_access = false;
            p = end;
            continue;
        }

        out.push_back( c );
        member_access = c == '.';
        ++p;
    }
    return out;
}

} // namespace

VectorType resolveType( const std::vector<VectorType>& declared, PrecisionCeiling ceiling,
                        const std::string& name ) {
    const int cap = ceilingRank( ceiling );
    int best_rank = -1;
    VectorType best = declared.front();
    for ( VectorType t : declared ) {
        if ( !isInt( t ) && vectorRank( t ) > cap ) continue; // ceiling veto
        if ( vectorRank( t ) > best_rank ) {
            best_rank = vectorRank( t );
            best = t;
        }
    }
    if ( best_rank >= 0 )
        return best;
    // The ceiling is a MAX, the declaration is a FLOOR. When every declared type
    // sits above the ceiling the binding keeps its LOWEST declared type rather
    // than being refused: an "always fp64" declaration must not be silently
    // demoted, and a fp32-min declaration under an fp16 ceiling runs at fp32
    // (the author's minimum contract wins over the run's ceiling). The binding
    // cross-check (JitRuntime) then requires the actual buffer type to match.
    best_rank = 1 << 30;
    for ( VectorType t : declared )
        if ( vectorRank( t ) < best_rank ) {
            best_rank = vectorRank( t );
            best = t;
        }
    return best;
}

namespace {

// One numeric literal (the strict grammar that used to be isValidBakedLiteral):
// sign, integer/decimal/hex-float, optional suffix, nothing else.
bool isNumberLiteral( const std::string& s ) {
    if ( s.empty() ) return false;
    std::size_t p = 0;
    if ( s[p] == '+' || s[p] == '-' ) ++p;
    if ( p >= s.size() ) return false;

    bool seen_digit = false;
    bool seen_dot = false;
    bool seen_exp = false;
    if ( p + 1 < s.size() && s[p] == '0' && ( s[p + 1] == 'x' || s[p + 1] == 'X' ) ) {
        p += 2;
        if ( p >= s.size() ) return false;
        // 0x<hexdigits>[.<hexdigits>][p[+-]<decdigits>][suffix]
        for ( ; p < s.size(); ++p ) {
            const char c = s[p];
            if ( std::isxdigit( static_cast<unsigned char>( c ) ) ) { seen_digit = true; continue; }
            if ( c == '.' && !seen_dot ) { seen_dot = true; continue; }
            break;
        }
        if ( p < s.size() && ( s[p] == 'p' || s[p] == 'P' ) && seen_digit ) {
            ++p;
            if ( p < s.size() && ( s[p] == '+' || s[p] == '-' ) ) ++p;
            bool exp_digit = false;
            for ( ; p < s.size() && std::isdigit( static_cast<unsigned char>( s[p] ) ); ++p ) exp_digit = true;
            if ( !exp_digit ) return false;
        }
        if ( !seen_digit ) return false;
        // Numeric suffix — must terminate the literal.
        if ( p == s.size() ) return true;
        if ( ( s[p] == 'f' || s[p] == 'F' || s[p] == 'h' || s[p] == 'H' ) && p + 1 == s.size() ) return true;
        if ( ( s[p] == 'l' || s[p] == 'L' ) && p + 2 == s.size() && ( s[p + 1] == 'f' || s[p + 1] == 'F' ) ) return true;
        return false;
    }

    for ( ; p < s.size(); ++p ) {
        const char c = s[p];
        if ( std::isdigit( static_cast<unsigned char>( c ) ) ) { seen_digit = true; continue; }
        if ( c == '.' && !seen_dot && !seen_exp ) { seen_dot = true; continue; }
        if ( ( c == 'e' || c == 'E' ) && seen_digit && !seen_exp ) {
            seen_exp = true;
            if ( p + 1 < s.size() && ( s[p + 1] == '+' || s[p + 1] == '-' ) ) ++p;
            continue;
        }
        // Numeric suffixes — must terminate the literal.
        if ( ( c == 'f' || c == 'F' || c == 'h' || c == 'H' ) && seen_digit ) {
            p += 1;
            return p == s.size();
        }
        if ( ( c == 'l' || c == 'L' ) && seen_digit && p + 1 < s.size()
             && ( s[p + 1] == 'f' || s[p + 1] == 'F' ) ) {
            p += 2;
            return p == s.size();
        }
        return false;
    }
    return seen_digit;
}

std::string trim( std::string s ) {
    const std::size_t a = s.find_first_not_of( " \t" );
    if ( a == std::string::npos ) return {};
    const std::size_t b = s.find_last_not_of( " \t" );
    return s.substr( a, b - a + 1 );
}

} // namespace

bool isValidBakedLiteral( const std::string& s ) {
    if ( s.empty() ) return false;
    // A single numeric literal, or a complex pair "re , im" (complex scalars
    // bake as `complex<T>(re, im)`).
    const std::size_t comma = s.find( ',' );
    if ( comma == std::string::npos ) return isNumberLiteral( s );
    if ( s.find( ',', comma + 1 ) != std::string::npos ) return false;
    const std::string lhs = trim( s.substr( 0, comma ) );
    const std::string rhs = trim( s.substr( comma + 1 ) );
    return isNumberLiteral( lhs ) && isNumberLiteral( rhs );
}

ResolvedBindings resolveBindings( const DslSource& src, const EmitConfig& cfg ) {
    ResolvedBindings out;

    // Per-vector index counters in canonical order.
    std::unordered_map<VectorType, int> next_index;
    for ( VectorType t : kCanonicalVectorOrder ) next_index[t] = 0;

    std::unordered_set<VectorType> used;
    for ( const DeclaredScalar& s : src.scalars ) {
        Binding b;
        b.name = s.name;
        b.declared = s.types;
        b.is_matrix = false;
        b.selected = resolveType( s.types, cfg.ceiling, s.name );

        const auto baked = cfg.bake_set.find( s.name );
        if ( baked != cfg.bake_set.end() ) {
            if ( !isValidBakedLiteral( baked->second ) )
                throw std::runtime_error( s.name + ": invalid baked literal '" + baked->second
                                          + "' (must be a plain numeric literal, no comments/strings)" );
            b.baked_value = baked->second;
            b.index = -1;
        } else {
            b.index = next_index[b.selected]++;
            used.insert( b.selected );
        }
        out.scalars.push_back( std::move( b ) );
    }

    for ( VectorType t : kCanonicalVectorOrder )
        if ( used.count( t ) ) out.used_vectors.push_back( t );

    // Matrices: inputs read, outputs write; a name in both is emitted once as
    // readwrite. A pointer-array matrix (`& matrix*`) binds the T** per-subgrid
    // pointer array (halo kernels): readwrite, no buffer index.
    std::unordered_set<std::string> emitted;
    for ( const DeclaredMatrix& m : src.inputs ) {
        Binding b;
        b.name = m.name;
        b.declared = m.types;
        b.is_matrix = true;
        b.is_pointer_array = m.pointer_array;
        b.readwrite = m.pointer_array; // pointer arrays are always written through
        b.selected = resolveType( m.types, cfg.ceiling, m.name );
        b.index = -1;
        out.matrices.push_back( std::move( b ) );
        emitted.insert( m.name );
    }
    for ( const DeclaredMatrix& m : src.outputs ) {
        if ( emitted.count( m.name ) ) {
            for ( Binding& b : out.matrices )
                if ( b.name == m.name ) b.readwrite = true;
            continue;
        }
        Binding b;
        b.name = m.name;
        b.declared = m.types;
        b.is_matrix = true;
        b.is_pointer_array = m.pointer_array;
        b.readwrite = true; // outputs are always written
        b.selected = resolveType( m.types, cfg.ceiling, m.name );
        b.index = -1;
        out.matrices.push_back( std::move( b ) );
        emitted.insert( m.name );
    }

    // Shared (`-- Shared --`): groupshared arrays, compile-time storage only.
    for ( const DeclaredShared& s : src.shared ) {
        Binding b;
        b.name = s.name;
        b.declared = s.types;
        b.is_shared = true;
        b.selected = resolveType( s.types, cfg.ceiling, s.name );
        b.index = -1;
        out.shared.push_back( std::move( b ) );
    }

    return out;
}

std::string substituteBody( const std::string& body, const ResolvedBindings& r ) {
    std::unordered_map<std::string, Binding> scalars;
    for ( const Binding& b : r.scalars ) scalars[b.name] = b;
    return rewriteBody( body, scalars );
}

} // namespace PHOENIX::DSL
