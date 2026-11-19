/**
 * @file summation_emitter.cpp
 * @brief Emits the RK summation kernels, including the per-component hook slice.
 */

#include "dsl/summation_emitter.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cctype>
#include <cstddef>
#include <functional>
#include <vector>
#include "misc/string_util.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief Projects declared types onto their real counterparts: complexX becomes floatX.
 * @param[in] types [const std::vector<VectorType>&] Declared types.
 * @return [std::vector<VectorType>] Same list with complex types replaced by their real counterparts.
 * @note Keeps scalar and buffer precision resolution identical under any ceiling, which
 *       the prelude's T-mixing operations require.
 */
std::vector<VectorType> realTypesOf( const std::vector<VectorType>& types ) {
    std::vector<VectorType> out;
    out.reserve( types.size() );
    for ( VectorType t : types ) {
        switch ( t ) {
            case VectorType::Complex32: out.push_back( VectorType::Float32 ); break;
            case VectorType::Complex64: out.push_back( VectorType::Float64 ); break;
            default: out.push_back( t );
        }
    }
    return out;
}

/**
 * @brief A Butcher weight as a double-precision Slang literal.
 * The `lf` suffix is Slang's double literal syntax, not C. Slang treats an unsuffixed
 * floating literal as `float`, so `1.0/6.0` would round to fp32 before the bake cast and
 * quietly lose the fp64 tableau.
 * @param[in] w [double] Weight value.
 * @return [std::string] Literal with 17 significant digits and an `lf` suffix.
 */
std::string weightLiteral( double w ) {
    std::ostringstream os;
    os << std::setprecision( 17 ) << w;
    std::string s = os.str();
    if ( s.find( '.' ) == std::string::npos && s.find( 'e' ) == std::string::npos
         && s.find( 'E' ) == std::string::npos )
        s += ".0";
    s += "lf";
    return s;
}

/**
 * @brief Builds the right-associative weighted K-sum expression.
 * Accumulates over the non-zero weights only, with the last term innermost. Weight n is
 * positional — it always multiplies stage n — so callers select a later stage by padding
 * with leading zeros, and skipping the zeros here makes that free. With no weight the
 * result is the exact zero `k[i] - k[i]`.
 * @param[in] weights [const std::vector<double>&] Butcher weights; weight n multiplies stage n.
 * @param[in] wprefix [const std::string&] Binding prefix of the weights ("w", or "phx_w" when hoisted).
 * @return [std::string] Slang expression for the weighted sum of the K stages.
 */
std::string sumTerms( const std::vector<double>& weights, const std::string& wprefix ) {
    std::vector<std::string> terms;
    for ( std::size_t n = 0; n < weights.size(); ++n )
        if ( weights[n] != 0.0 )
            terms.push_back( wprefix + std::to_string( n ) + " * k[i + " + std::to_string( n ) + " * stage_stride]" );
    if ( terms.empty() ) return "k[i] - k[i]";
    std::string out = terms.back();
    for ( std::size_t t = terms.size() - 1; t-- > 0; )
        out = terms[t] + " + (" + out + ")";
    return out;
}

/**
 * @brief Emits the mode's `dt * res` update line.
 * @param[in] complex_dt [bool] When true the increment is applied as -i·dt through cmi_conjugate.
 * @param[in] lhs [const std::string&] Assigned expression.
 * @param[in] rhs [const std::string&] Base the increment is added to.
 * @param[in] dt_name [const std::string&] Name of the time-step binding.
 * @return [std::string] Slang statement ending in a newline.
 */
std::string dtUpdate( bool complex_dt, const std::string& lhs, const std::string& rhs, const std::string& dt_name ) {
    if ( complex_dt )
        return lhs + " = " + rhs + " + cmi_conjugate(" + dt_name + " * res);\n";
    return lhs + " = " + rhs + " + " + dt_name + " * res;\n";
}

/**
 * @brief True when @p stmt contains an exact `out(<target>)` accessor.
 * @param[in] stmt [const std::string&] Statement text.
 * @param[in] target [const std::string&] Component name.
 * @return [bool] True when an `out(<target>)` accessor occurs outside comments and literals.
 */
bool containsOutAccessor( const std::string& stmt, const std::string& target ) {
    const std::size_t n = stmt.size();
    std::size_t i = 0;
    while ( i < n ) {
        const char c = stmt[i];
        if ( c == '/' && i + 1 < n && ( stmt[i + 1] == '/' || stmt[i + 1] == '*' ) ) {
            const std::size_t end = stmt[i + 1] == '/' ? stmt.find( '\n', i ) : stmt.find( "*/", i + 2 );
            i = end == std::string::npos ? n : end + ( stmt[i + 1] == '/' ? 0 : 2 );
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t end = stmt.find( c, i + 1 );
            i = end == std::string::npos ? n : end + 1;
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t j = i + 1;
            while ( j < n && Str::isIdentChar( static_cast<unsigned char>( stmt[j] ) ) ) ++j;
            const std::string id = stmt.substr( i, j - i );
            if ( id == "out" ) {
                std::size_t k = j;
                while ( k < n && std::isspace( static_cast<unsigned char>( stmt[k] ) ) ) ++k;
                if ( k < n && stmt[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( stmt[k] ) ) ) ++k;
                    const std::size_t m0 = k;
                    while ( k < n && Str::isIdentChar( static_cast<unsigned char>( stmt[k] ) ) ) ++k;
                    const std::string name = stmt.substr( m0, k - m0 );
                    std::size_t t = k;
                    while ( t < n && std::isspace( static_cast<unsigned char>( stmt[t] ) ) ) ++t;
                    if ( name == target && t < n && stmt[t] == ')' ) return true;
                }
            }
            i = j;
            continue;
        }
        ++i;
    }
    return false;
}

/**
 * @brief Keeps only the hook statements that assign `out(<target>)`.
 * The `#if` / `#else` / `#endif` structure wrapping a kept statement is preserved, an
 * empty branch is dropped, and a directive whose branches are both empty disappears.
 * Comments and string or char literals are opaque. This is what lets one system-wide hook
 * feed per-component kernels: the hook may write several outputs, and each kernel keeps
 * only its own statement.
 * @param[in] body [const std::string&] Hook body.
 * @param[in] target [const std::string&] State component whose statements are kept.
 * @return [std::string] Kept statements with their preprocessor structure.
 */
std::string sliceHookBody( const std::string& body, const std::string& target ) {
    std::vector<std::string> lines;
    {
        std::size_t start = 0;
        while ( start <= body.size() ) {
            std::size_t nl = body.find( '\n', start );
            if ( nl == std::string::npos ) {
                lines.push_back( body.substr( start ) );
                break;
            }
            lines.push_back( body.substr( start, nl - start ) );
            start = nl + 1;
        }
    }
    const auto trimmed = []( const std::string& s ) {
        std::size_t a = 0, b = s.size();
        while ( a < b && std::isspace( static_cast<unsigned char>( s[a] ) ) ) ++a;
        while ( b > a && std::isspace( static_cast<unsigned char>( s[b - 1] ) ) ) --b;
        return s.substr( a, b - a );
    };
    const auto directive = [&]( const std::string& line ) -> std::string {
        const std::string t = trimmed( line );
        if ( t.size() < 2 || t[0] != '#' ) return {};
        std::size_t j = 1;
        while ( j < t.size() && std::isalpha( static_cast<unsigned char>( t[j] ) ) ) ++j;
        return t.substr( 1, j - 1 );
    };

    std::function<std::string( std::size_t, std::size_t )> parse = [&]( std::size_t begin, std::size_t end ) -> std::string {
        std::string out;
        std::size_t i = begin;
        while ( i < end ) {
            const std::string dir = directive( lines[i] );
            if ( dir == "if" ) {
                int depth = 1;
                std::size_t j = i + 1, else_at = std::string::npos;
                for ( ; j < end && depth > 0; ++j ) {
                    const std::string d = directive( lines[j] );
                    if ( d == "if" ) ++depth;
                    else if ( d == "endif" ) --depth;
                    else if ( d == "else" && depth == 1 ) else_at = j;
                }
                const std::size_t endif_at = ( j > 0 ) ? j - 1 : i;
                const std::size_t then_end = else_at == std::string::npos ? endif_at : else_at;
                const std::string then_body = parse( i + 1, then_end );
                const std::string else_body = else_at == std::string::npos
                                                  ? std::string()
                                                  : parse( else_at + 1, endif_at );
                if ( !then_body.empty() || !else_body.empty() ) {
                    out += lines[i] + "\n";
                    out += then_body;
                    if ( else_at != std::string::npos ) {
                        out += lines[else_at] + "\n";
                        out += else_body;
                    }
                    out += lines[endif_at] + "\n";
                }
                i = endif_at + 1;
                continue;
            }
            if ( dir == "else" || dir == "endif" ) {
                ++i;
                continue;
            }
            std::string stmt;
            std::size_t k = i;
            while ( k < end ) {
                stmt += lines[k] + "\n";
                if ( trimmed( lines[k] ).find( ';' ) != std::string::npos ) break;
                ++k;
            }
            if ( containsOutAccessor( stmt, target ) ) out += stmt;
            i = k + 1;
        }
        return out;
    };

    return parse( 0, lines.size() );
}

/**
 * @brief Rewrites the hook's `in()` / `out()` accessors to concrete binding names.
 * @param[in] body [const std::string&] Sliced hook body.
 * @param[in] target [const std::string&] State component the kernel writes.
 * @param[in] in_binding [const std::string&] Binding name substituted for `in(<target>)`.
 * @param[in] out_binding [const std::string&] Binding name substituted for `out(<target>)`.
 * @throws std::runtime_error When the body contains `out(<name>)` for a name other than @p target.
 * @return [std::string] Body with the accessors replaced by binding names.
 * @note `in(<other>)` becomes the extra input `in_<other>`; the slicer should already
 *       have removed any `out(<other>)`.
 */
std::string rewriteHookAccessors( const std::string& body, const std::string& target,
                                  const std::string& in_binding, const std::string& out_binding ) {
    std::string out;
    out.reserve( body.size() + 32 );
    const std::size_t n = body.size();
    std::size_t i = 0;
    while ( i < n ) {
        const char c = body[i];
        if ( c == '/' && i + 1 < n && body[i + 1] == '/' ) {
            const std::size_t nl = body.find( '\n', i );
            const std::size_t end = nl == std::string::npos ? n : nl;
            out.append( body, i, end - i );
            i = end;
            continue;
        }
        if ( c == '/' && i + 1 < n && body[i + 1] == '*' ) {
            const std::size_t close = body.find( "*/", i + 2 );
            const std::size_t end = close == std::string::npos ? n : close + 2;
            out.append( body, i, end - i );
            i = end;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const std::size_t close = body.find( c, i + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, i, end - i );
            i = end;
            continue;
        }
        if ( Str::isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t j = i + 1;
            while ( j < n && Str::isIdentChar( static_cast<unsigned char>( body[j] ) ) ) ++j;
            const std::string id = body.substr( i, j - i );
            if ( id == "in" || id == "out" ) {
                std::size_t k = j;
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
                        if ( id == "out" ) {
                            if ( name != target )
                                throw std::runtime_error( "emitSummationSource: summation hook writes out("
                                                          + name + ") but this kernel is for out(" + target + ")" );
                            out += out_binding;
                        } else {
                            out += ( name == target ) ? in_binding : ( "in_" + name );
                        }
                        i = t + 1;
                        continue;
                    }
                }
            }
            out.append( body, i, j - i );
            i = j;
            continue;
        }
        out.push_back( c );
        ++i;
    }
    return out;
}

/**
 * @brief The resolved hook text for this kernel, or empty when it contributes nothing.
 * @param[in] o [const SummationOptions&] Options carrying the hook body, target and mode.
 * @return [std::string] Hook statements for this kernel, or empty when it contributes none.
 */
std::string hookSnippet( const SummationOptions& o ) {
    if ( o.hook_body.empty() ) return {};
    const std::string sliced = sliceHookBody( o.hook_body, o.hook_target );
    if ( sliced.empty() ) return {};
    const std::string in_binding = o.mode == SummationMode::AddToInput ? "io" : "in";
    const std::string out_binding = o.mode == SummationMode::AddToInput ? "io" : "out";
    return rewriteHookAccessors( sliced, o.hook_target, in_binding, out_binding );
}

/**
 * @brief The per-element body: the weighted K-sum and the mode's update, with `i` as index.
 * Hoisting matters off the baked path: the scalars then live in a device buffer that the
 * loop's store may alias, so without a local the compiler reloads the same address for
 * every element. The hook runs after the dt update, and `w_sum` (the sum of the Butcher
 * weights) is provided unconditionally because the GP Langevin term multiplies by it.
 * @param[in] o [const SummationOptions&] Options carrying weights, mode and flags.
 * @param[in] hoisted [bool] True when the multi-element path has already read `dt` and the weights
 *        into locals, which the body then uses.
 * @return [std::string] Slang statements for one element.
 */
std::string coreBody( const SummationOptions& o, bool hoisted = false ) {
    const std::size_t n = o.weights.size();
    const std::string dt_name = hoisted ? "phx_dt" : "dt";
    const std::string wp = hoisted ? "phx_w" : "w";
    std::string b;
    b += "    var res = ";
    b += sumTerms( o.weights, wp );
    b += ";\n";

    switch ( o.mode ) {
        case SummationMode::SumToInput:
            b += dtUpdate( o.complex_dt, "out[i]", "in[i]", dt_name );
            break;
        case SummationMode::AddToInput:
            b += dtUpdate( o.complex_dt, "io[i]", "io[i]", dt_name );
            break;
        case SummationMode::Error:
            if ( o.reset )
                b += "    rk_error[i] = cabs2(" + dt_name + " * res);\n";
            else
                b += "    rk_error[i] = rk_error[i] + cabs2(" + dt_name + " * res);\n";
            break;
    }

    if ( o.mode != SummationMode::Error ) {
        const std::string hook = hookSnippet( o );
        if ( !hook.empty() ) {
            b += "    var w_sum = " + wp + "0";
            for ( std::size_t k = 1; k < n; ++k ) b += " + " + wp + std::to_string( k );
            b += ";\n";
            b += hook;
        }
    }
    return b;
}

/**
 * @brief The complete body for the configured elements-per-thread.
 * Above one element per thread the vectorized prologue is in effect: it declares the flat
 * index, the domain size and the strides but not `i`, and the loop maps each flat index
 * to the padded subgrid index itself. The per-element arithmetic is unchanged, so the
 * result matches the one-element kernel, and the scalars are hoisted before the loop for
 * the aliasing reason given in coreBody.
 * @param[in] o [const SummationOptions&] Options carrying weights, mode, hook and elements_per_thread.
 * @return [std::string] Slang kernel body.
 */
std::string buildBody( const SummationOptions& o ) {
    if ( o.elements_per_thread <= 1 ) return coreBody( o );

    std::string b;
    b += "    var phx_W = PHOENIX_GEOM_N_C + 2 * PHOENIX_GEOM_CH;\n";
    b += "    var phx_dt = dt;\n";
    for ( std::size_t k = 0; k < o.weights.size(); ++k )
        b += "    var phx_w" + std::to_string( k ) + " = w" + std::to_string( k ) + ";\n";

    b += "    for (int phx_e = 0; phx_e < PHOENIX_EPT; ++phx_e)\n";
    b += "    {\n";
    b += "        var phx_t = phx_tidx * PHOENIX_EPT + phx_e;\n";
    b += "        if (phx_t >= phx_domain) break;\n";
    b += "        var phx_r = phx_t / phx_W;\n";
    b += "        var phx_c = phx_t % phx_W;\n";
    b += "        var i = row_stride * (phx_r + PHOENIX_GEOM_HALO - PHOENIX_GEOM_CH)"
         " + (PHOENIX_GEOM_HALO - PHOENIX_GEOM_CH) + phx_c;\n";
    b += coreBody( o, true );
    b += "    }\n";
    return b;
}

}

std::string sliceSummationHook( const std::string& body, const std::string& target ) {
    return sliceHookBody( body, target );
}

SummationSpec emitSummationSource( const SummationOptions& opts ) {
    if ( opts.weights.empty() )
        throw std::runtime_error( "emitSummationSource: no Butcher weights" );
    if ( opts.buffer_types.empty() )
        throw std::runtime_error( "emitSummationSource: empty buffer_types" );

    const std::vector<VectorType> real = realTypesOf( opts.buffer_types );
    const std::size_t n = opts.weights.size();

    SummationSpec out;
    DslSource& src = out.source;

    const auto add_scalar = [&]( const std::string& name, const std::vector<VectorType>& types ) {
        src.scalars.push_back( { name, types } );
    };
    const auto add_matrix = [&]( const std::string& name, const std::vector<VectorType>& types, bool out_section ) {
        ( out_section ? src.outputs : src.inputs ).push_back( { name, types } );
    };

    if ( opts.mode == SummationMode::AddToInput ) {
        add_matrix( "k", opts.buffer_types, false );
        add_matrix( "io", opts.buffer_types, false );
        add_matrix( "io", opts.buffer_types, true );
    } else {
        add_matrix( "k", opts.buffer_types, false );
        if ( opts.mode == SummationMode::SumToInput ) add_matrix( "in", opts.buffer_types, false );
        add_matrix( opts.mode == SummationMode::SumToInput ? "out" : "rk_error",
                    opts.mode == SummationMode::SumToInput ? opts.buffer_types : real, true );
    }

    add_scalar( "dt", real );
    for ( std::size_t k = 0; k < n; ++k ) add_scalar( "w" + std::to_string( k ), real );

    if ( !hookSnippet( opts ).empty() ) {
        for ( const SummationHookBinding& b : opts.hook_inputs )
            add_matrix( b.name, b.types, false );
        for ( const SummationHookBinding& s : opts.hook_scalars )
            add_scalar( s.name, s.types );
    }

    src.body = buildBody( opts );

    for ( std::size_t k = 0; k < n; ++k ) out.baked_weights["w" + std::to_string( k )] = weightLiteral( opts.weights[k] );
    return out;
}

}
