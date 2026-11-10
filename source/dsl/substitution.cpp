/**
 * @file substitution.cpp
 * @brief Type selection and the textual body substitution pass.
 */

#include "dsl/substitution.hpp"

#include <cctype>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <cstddef>

namespace PHOENIX::DSL {

namespace {

/**
 * @brief Rank of @p c on the same scale as the precision ranks.
 * @param[in] c [PrecisionCeiling] TODO
 * @return [int] TODO
 */
int ceilingRank( PrecisionCeiling c ) {
    switch ( c ) {
        case PrecisionCeiling::FP16: return 0;
        case PrecisionCeiling::FP32: return 1;
        case PrecisionCeiling::FP64: return 2;
    }
    return 2;
}

/**
 * @brief True for the two integer types, which the fp ceiling never vetoes.
 * @param[in] t [VectorType] TODO
 * @return [bool] TODO
 */
bool isInt( VectorType t ) { return t == VectorType::Int32 || t == VectorType::Int64; }

/**
 * @brief True for the characters an identifier may contain after its first.
 * @param[in] c [unsigned char] TODO
 * @return [bool] TODO
 */
bool isIdentifierChar( unsigned char c ) { return std::isalnum( c ) || c == '_'; }

/**
 * @brief Rewrites standalone scalar names in @p body to their argument accesses.
 * The scanner skips comments, string literals and `.`-member accesses, so only whole
 * identifiers outside those contexts are replaced; a baked scalar is left as written
 * because its name resolves through a `#define`.
 * @param[in] body [const std::string&] TODO
 * @param[in] scalars [const std::unordered_map<std::string, Binding>&] TODO
 * @return [std::string] TODO
 */
std::string rewriteBody( const std::string& body,
                         const std::unordered_map<std::string, Binding>& scalars ) {
    std::string out;
    out.reserve( body.size() + 64 );

    const std::size_t n = body.size();
    std::size_t p = 0;
    bool member_access = false; ///< previous non-space character was '.'

    while ( p < n ) {
        const char c = body[p];

        if ( c == '/' && p + 1 < n && body[p + 1] == '/' ) {
            const std::size_t nl = body.find( '\n', p );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( body, p, end - p );
            member_access = false;
            p = end;
            continue;
        }
        if ( c == '/' && p + 1 < n && body[p + 1] == '*' ) {
            const std::size_t close = body.find( "*/", p + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( body, p, end - p );
            member_access = false;
            p = end;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const char q = c;
            const std::size_t end = body.find( q, p + 1 );
            const std::size_t stop = end == std::string::npos ? n : end + 1;
            out.append( body, p, stop - p );
            member_access = false;
            p = stop;
            continue;
        }
        if ( std::isalpha( static_cast<unsigned char>( c ) ) || c == '_' ) {
            std::size_t end = p + 1;
            while ( end < n && isIdentifierChar( static_cast<unsigned char>( body[end] ) ) ) ++end;
            const std::string tok = body.substr( p, end - p );

            const auto it = scalars.find( tok );
            if ( !member_access && it != scalars.end() && !it->second.baked_value.empty() ) {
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

}

VectorType resolveType( const std::vector<VectorType>& declared, PrecisionCeiling ceiling,
                        const std::string& name ) {
    const int cap = ceilingRank( ceiling );
    int best_rank = -1;
    VectorType best = declared.front();
    for ( VectorType t : declared ) {
        if ( !isInt( t ) && vectorRank( t ) > cap ) continue;
        if ( vectorRank( t ) > best_rank ) {
            best_rank = vectorRank( t );
            best = t;
        }
    }
    if ( best_rank >= 0 )
        return best;
    best_rank = 1 << 30;
    for ( VectorType t : declared )
        if ( vectorRank( t ) < best_rank ) {
            best_rank = vectorRank( t );
            best = t;
        }
    return best;
}

namespace {

/**
 * @brief True when @p s is one numeric literal: sign, digits, optional exponent and suffix.
 * @param[in] s [const std::string&] TODO
 * @return [bool] TODO
 */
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

/**
 * @brief Copy of @p s without leading or trailing blanks.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string trim( std::string s ) {
    const std::size_t a = s.find_first_not_of( " \t" );
    if ( a == std::string::npos ) return {};
    const std::size_t b = s.find_last_not_of( " \t" );
    return s.substr( a, b - a + 1 );
}

}

bool isValidBakedLiteral( const std::string& s ) {
    if ( s.empty() ) return false;
    const std::size_t comma = s.find( ',' );
    if ( comma == std::string::npos ) return isNumberLiteral( s );
    if ( s.find( ',', comma + 1 ) != std::string::npos ) return false;
    const std::string lhs = trim( s.substr( 0, comma ) );
    const std::string rhs = trim( s.substr( comma + 1 ) );
    return isNumberLiteral( lhs ) && isNumberLiteral( rhs );
}

ResolvedBindings resolveBindings( const DslSource& src, const EmitConfig& cfg ) {
    ResolvedBindings out;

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

    std::unordered_set<std::string> emitted;
    for ( const DeclaredMatrix& m : src.inputs ) {
        Binding b;
        b.name = m.name;
        b.declared = m.types;
        b.is_matrix = true;
        b.is_pointer_array = m.pointer_array;
        b.readwrite = m.pointer_array;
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
        b.readwrite = true;
        b.selected = resolveType( m.types, cfg.ceiling, m.name );
        b.index = -1;
        out.matrices.push_back( std::move( b ) );
        emitted.insert( m.name );
    }

    for ( const DeclaredShared& s : src.shared ) {
        Binding b;
        b.name = s.name;
        b.declared = s.types;
        b.is_shared = true;
        b.shared_extent = s.extent;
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

}
