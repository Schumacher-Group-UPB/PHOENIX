#include "dsl/summation_emitter.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cctype>
#include <cstddef>
#include <functional>
#include <vector>

namespace PHOENIX::DSL {

namespace {

// Real-projected declared types for scalar params: complexX -> floatX, real/int
// unchanged. Guarantees scalars and buffers resolve to the same precision
// under any ceiling (the prelude's T-mixing ops require matching T).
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

// Butcher weight as a double-precision literal so the bake cast
// `float(...)`/`double(...)` rounds correctly for every selected precision.
//
// The `lf` suffix is SLANG literal syntax for a double, not C. In Slang an
// unsuffixed floating literal is `float` (single precision), so writing
// `1.0/6.0` here would round to fp32 before the bake cast and quietly lose the
// fp64 tableau. This file otherwise reads like C++ codegen, hence the note.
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

// Emit the weighted K-sum: right-associative accumulation over the NON-ZERO
// weights, `w0*K0 + (w2*K2 + (w3*K3 + ...))`, with the last weight's term
// innermost. Weight n is positional -- it always multiplies stage n, so callers
// select a later stage by padding with leading zeros (see the contract on
// DispatcherCUDA::intermediateSumK); skipping the zeros here makes that free.
//
// `wprefix` is the binding name of the weights ("w" for the classic one-element
// kernel, "phx_w" when the multi-element path hoisted them into registers).
std::string sumTerms( const std::vector<double>& weights, const std::string& wprefix ) {
    std::vector<std::string> terms;
    for ( std::size_t n = 0; n < weights.size(); ++n )
        if ( weights[n] != 0.0 )
            terms.push_back( wprefix + std::to_string( n ) + " * k[i + " + std::to_string( n ) + " * stage_stride]" );
    if ( terms.empty() ) return "k[i] - k[i]"; // exact zero (no weight -> res = 0)
    std::string out = terms.back();
    for ( std::size_t t = terms.size() - 1; t-- > 0; )
        out = terms[t] + " + (" + out + ")";
    return out;
}

std::string dtUpdate( bool complex_dt, const std::string& lhs, const std::string& rhs, const std::string& dt_name ) {
    if ( complex_dt )
        return lhs + " = " + rhs + " + cmi_conjugate(" + dt_name + " * res);\n";
    return lhs + " = " + rhs + " + " + dt_name + " * res;\n";
}

bool isIdentStartCh( unsigned char c ) { return std::isalpha( c ) || c == '_'; }
bool isIdentCharCh( unsigned char c ) { return std::isalnum( c ) || c == '_'; }

// True when `stmt` contains an `out(<target>)` accessor (exact name match).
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
        if ( isIdentStartCh( static_cast<unsigned char>( c ) ) ) {
            std::size_t j = i + 1;
            while ( j < n && isIdentCharCh( static_cast<unsigned char>( stmt[j] ) ) ) ++j;
            const std::string id = stmt.substr( i, j - i );
            if ( id == "out" ) {
                std::size_t k = j;
                while ( k < n && std::isspace( static_cast<unsigned char>( stmt[k] ) ) ) ++k;
                if ( k < n && stmt[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( stmt[k] ) ) ) ++k;
                    const std::size_t m0 = k;
                    while ( k < n && isIdentCharCh( static_cast<unsigned char>( stmt[k] ) ) ) ++k;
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

// Split the hook body into top-level items and keep only the statements that
// assign `out(<target>)`, preserving the `#if`/`#else`/`#endif` structure that
// wraps them. A branch that ends up empty is dropped; a directive whose both
// branches are empty disappears entirely. Comments and string/char literals are
// opaque. This is what lets one system-wide hook feed per-component summation
// kernels (e.g. the TE/TM hook writes both `out(psi_plus)` and
// `out(psi_minus)`; each kernel gets only its own statement).
std::string sliceHookBody( const std::string& body, const std::string& target ) {
    // Line-oriented: directives are line-based, statements end at a top-level
    // `;`. The hook grammar is simple enough that this is exact.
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
                // Find the matching #else / #endif at this nesting level.
                int depth = 1;
                std::size_t j = i + 1, else_at = std::string::npos;
                for ( ; j < end && depth > 0; ++j ) {
                    const std::string d = directive( lines[j] );
                    if ( d == "if" ) ++depth;
                    else if ( d == "endif" ) --depth;
                    else if ( d == "else" && depth == 1 ) else_at = j;
                }
                const std::size_t endif_at = ( j > 0 ) ? j - 1 : i; // j points past #endif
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
            if ( dir == "else" || dir == "endif" ) { // unmatched at this level: skip
                ++i;
                continue;
            }
            // Accumulate one statement up to and including the top-level `;`.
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

// Rewrite the hook's accessors to concrete binding names. `out(<target>)` and
// `in(<target>)` bind to the kernel's own output/input; `in(<other>)` becomes
// the extra input `in_<other>`; `out(<other>)` cannot be served by this kernel
// and throws (the slicer should already have removed it).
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
        if ( isIdentStartCh( static_cast<unsigned char>( c ) ) ) {
            std::size_t j = i + 1;
            while ( j < n && isIdentCharCh( static_cast<unsigned char>( body[j] ) ) ) ++j;
            const std::string id = body.substr( i, j - i );
            if ( id == "in" || id == "out" ) {
                std::size_t k = j;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                if ( k < n && body[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                    const std::size_t m0 = k;
                    while ( k < n && isIdentCharCh( static_cast<unsigned char>( body[k] ) ) ) ++k;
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

// The resolved hook text for this kernel, or empty when there is nothing to do.
std::string hookSnippet( const SummationOptions& o ) {
    if ( o.hook_body.empty() ) return {};
    const std::string sliced = sliceHookBody( o.hook_body, o.hook_target );
    if ( sliced.empty() ) return {};
    const std::string in_binding = o.mode == SummationMode::AddToInput ? "io" : "in";
    const std::string out_binding = o.mode == SummationMode::AddToInput ? "io" : "out";
    return rewriteHookAccessors( sliced, o.hook_target, in_binding, out_binding );
}

// The per-element body: the weighted K-sum and the mode's update, using `i` as
// the (already resolved) element index. This is the whole body for the classic
// one-element-per-thread kernel; the multi-element path calls it inside a loop.
//
// With `hoisted` the multi-element path has already read `dt` and the Butcher
// weights into registers (`phx_dt`, `phx_w0`, ...), and the body uses those.
// That matters on the un-baked path, where the scalars live in a device buffer:
// the loop's store may alias it, so the compiler reloads them for every element
// (a repeated LDG of the same address in SASS) unless the value is a local.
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
            // cabs2 is the prelude's complex |z|^2.
            if ( o.reset )
                b += "    rk_error[i] = cabs2(" + dt_name + " * res);\n";
            else
                b += "    rk_error[i] = rk_error[i] + cabs2(" + dt_name + " * res);\n";
            break;
    }

    // Inject the system hook after the dt update. `w_sum` (the sum of the
    // Butcher weights) is the conventional coefficient the GP Langevin term
    // multiplies by; it is provided unconditionally so a hook may use it. The
    // hook itself is opaque to this emitter.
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

// The full body. With elements_per_thread > 1 the vectorized prologue is in
// effect: it declares `phx_tidx` / `phx_domain` / `row_stride` / `stage_stride`
// but NOT `i`, and this loop maps each flat domain index to the padded subgrid
// index itself. The per-element arithmetic is untouched, so the result is
// identical to the one-element kernel.
//
// The scalars are hoisted into locals before the loop (see coreBody): on the
// un-baked path they are device-buffer reads that the compiler otherwise repeats
// for every element, because the loop's store may alias the scalar buffer. This
// is the one summation codegen change that showed up as a real cost in SASS; the
// kernels are otherwise at the memory roof for any grid that is not
// launch-latency bound.
std::string buildBody( const SummationOptions& o ) {
    if ( o.elements_per_thread <= 1 ) return coreBody( o );

    std::string b;
    b += "    var phx_W = PHOENIX_GEOM_N_C + 2 * PHOENIX_GEOM_CH;\n";
    // Scalar hoists: see coreBody's note.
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
    b += coreBody( o, /*hoisted=*/true );
    b += "    }\n";
    return b;
}

} // namespace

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
        add_matrix( "io", opts.buffer_types, true ); // inout
    } else {
        add_matrix( "k", opts.buffer_types, false );
        if ( opts.mode == SummationMode::SumToInput ) add_matrix( "in", opts.buffer_types, false );
        add_matrix( opts.mode == SummationMode::SumToInput ? "out" : "rk_error",
                    opts.mode == SummationMode::SumToInput ? opts.buffer_types : real, true );
    }

    add_scalar( "dt", real );
    for ( std::size_t k = 0; k < n; ++k ) add_scalar( "w" + std::to_string( k ), real );

    // The hook's extra matrices/scalars are declared as inputs. They are only
    // added when the hook actually contributes to this kernel, so a component
    // the hook does not touch carries no extra signature.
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

} // namespace PHOENIX::DSL
