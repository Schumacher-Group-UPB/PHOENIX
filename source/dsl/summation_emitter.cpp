// Summation-kernel emitter (include/dsl/summation_emitter.hpp).
// Butcher tableau + RK wiring flags -> DslSource (weights as baked scalar params).

#include "dsl/summation_emitter.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <cstddef>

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
// This matches the retired AOT's `sum_single_k` (kernel_summation.cuh), which is
// what `runge_sum_to_input_kw` used -- but note the AOT only reached that path for
// MORE than 7 weights. For 1-7 weights it used the hard-coded `k1`..`k7` variants,
// which are left-associative and retain `0*K` terms. So this form is mathematically
// equivalent to the AOT and cheaper, but it is not bit-for-bit the AOT's rounding on
// the tableaus that actually ship.
std::string sumTerms( const std::vector<double>& weights ) {
    std::vector<std::string> terms;
    for ( std::size_t n = 0; n < weights.size(); ++n )
        if ( weights[n] != 0.0 )
            terms.push_back( "w" + std::to_string( n ) + " * k[i + " + std::to_string( n ) + " * stage_stride]" );
    if ( terms.empty() ) return "k[i] - k[i]"; // exact zero (no weight -> res = 0)
    std::string out = terms.back();
    for ( std::size_t t = terms.size() - 1; t-- > 0; )
        out = terms[t] + " + (" + out + ")";
    return out;
}

std::string dtUpdate( bool complex_dt, const std::string& lhs, const std::string& rhs ) {
    if ( complex_dt )
        return lhs + " = " + rhs + " + cmi_conjugate(dt * res);\n";
    return lhs + " = " + rhs + " + dt * res;\n";
}

std::string dwTerm( bool include_reservoir ) {
    if ( include_reservoir )
        return "w_sum * random_number[i] * csqrt((R * reservoir_plus[i] + gamma_c) / (4.0 * dV))";
    return "w_sum * random_number[i] * sqrt(gamma_c / (4.0 * dV))";
}

// The per-element body: the weighted K-sum and the mode's update, using `i` as
// the (already resolved) element index. This is the whole body for the classic
// one-element-per-thread kernel; the multi-element path calls it inside a loop.
std::string coreBody( const SummationOptions& o ) {
    const std::size_t n = o.weights.size();
    std::string b;
    b += "    var res = ";
    b += sumTerms( o.weights );
    b += ";\n";

    switch ( o.mode ) {
        case SummationMode::SumToInput:
            b += dtUpdate( o.complex_dt, "out[i]", "in[i]" );
            if ( o.include_dw ) {
                b += "    var w_sum = w0";
                for ( std::size_t k = 1; k < n; ++k ) b += " + w" + std::to_string( k );
                b += ";\n";
                b += "    out[i] = out[i] + ";
                b += dwTerm( o.include_reservoir );
                b += ";\n";
            }
            break;
        case SummationMode::AddToInput:
            b += dtUpdate( o.complex_dt, "io[i]", "io[i]" );
            if ( o.include_dw ) {
                b += "    var w_sum = w0";
                for ( std::size_t k = 1; k < n; ++k ) b += " + w" + std::to_string( k );
                b += ";\n";
                b += "    io[i] = io[i] + ";
                b += dwTerm( o.include_reservoir );
                b += ";\n";
            }
            break;
        case SummationMode::Error:
            // cabs2 is the prelude's complex |z|^2 (abs2 is not defined there).
            if ( o.reset )
                b += "    rk_error[i] = cabs2(dt * res);\n";
            else
                b += "    rk_error[i] = rk_error[i] + cabs2(dt * res);\n";
            break;
    }
    return b;
}

// The full body. With elements_per_thread > 1 the vectorized prologue is in
// effect: it declares `phx_tidx` / `phx_domain` / `row_stride` / `stage_stride`
// but NOT `i`, and this loop maps each flat domain index to the padded subgrid
// index itself. The per-element arithmetic is untouched, so the result is
// identical to the one-element kernel.
std::string buildBody( const SummationOptions& o ) {
    if ( o.elements_per_thread <= 1 ) return coreBody( o );

    std::string b;
    b += "    var phx_W = PHOENIX_GEOM_N_C + 2 * PHOENIX_GEOM_CH;\n";
    b += "    for (int phx_e = 0; phx_e < PHOENIX_EPT; ++phx_e)\n";
    b += "    {\n";
    b += "        var phx_t = phx_tidx * PHOENIX_EPT + phx_e;\n";
    b += "        if (phx_t >= phx_domain) break;\n";
    b += "        var phx_r = phx_t / phx_W;\n";
    b += "        var phx_c = phx_t % phx_W;\n";
    b += "        var i = row_stride * (phx_r + PHOENIX_GEOM_HALO - PHOENIX_GEOM_CH)"
         " + (PHOENIX_GEOM_HALO - PHOENIX_GEOM_CH) + phx_c;\n";
    b += coreBody( o );
    b += "    }\n";
    return b;
}

} // namespace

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
    if ( opts.include_dw ) {
        add_matrix( "random_number", real, false );
        if ( opts.include_reservoir ) add_matrix( "reservoir_plus", opts.buffer_types, false );
        add_scalar( "gamma_c", real );
        add_scalar( "R", real );
        add_scalar( "dV", real );
    }

    src.body = buildBody( opts );

    for ( std::size_t k = 0; k < n; ++k ) out.baked_weights["w" + std::to_string( k )] = weightLiteral( opts.weights[k] );
    return out;
}

} // namespace PHOENIX::DSL
