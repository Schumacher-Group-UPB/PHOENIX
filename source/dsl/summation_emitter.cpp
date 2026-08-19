// B234 subplan 13 / D-18: summation-kernel emitter (include/dsl/summation_emitter.hpp).
// Butcher tableau + RK wiring flags -> DslSource (weights as baked scalar params).

#include "dsl/summation_emitter.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>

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

// Butcher weight as a double-precision literal (lf suffix) so the bake cast
// `float(...)`/`double(...)` rounds correctly for every selected precision.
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

std::string sumTerms( std::size_t n ) {
    std::string out = "w0 * k[i + 0 * stage_stride]";
    for ( std::size_t k = 1; k < n; ++k )
        out += " + w" + std::to_string( k ) + " * k[i + " + std::to_string( k ) + " * stage_stride]";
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

std::string buildBody( const SummationOptions& o ) {
    const std::size_t n = o.weights.size();
    std::string b;
    b += "    var res = ";
    b += sumTerms( n );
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
            if ( o.reset )
                b += "    rk_error[i] = abs2(dt * res);\n";
            else
                b += "    rk_error[i] = rk_error[i] + abs2(dt * res);\n";
            break;
    }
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
