// B234 subplan 13: kernel emitter (include/dsl/emitter.hpp).

#include "dsl/emitter.hpp"

#include <stdexcept>
#include <utility>

#include "dsl/parser.hpp"

namespace PHOENIX::DSL {

namespace {

void appendBindingLine( std::string& out, const Binding& b ) {
    out += "  ";
    out += b.name;
    out += "  ";
    for ( std::size_t k = 0; k < b.declared.size(); ++k ) {
        if ( k ) out += '|';
        out += vectorTypeName( b.declared[k] );
    }
    out += " -> ";
    out += vectorTypeName( b.selected );

    if ( b.is_matrix ) {
        if ( b.is_pointer_array )
            out += "  [matrix*, pointer array]";
        else
            out += b.readwrite ? "  [matrix, readwrite]" : "  [matrix, input]";
    } else if ( b.is_shared ) {
        out += "  [groupshared]";
    } else if ( !b.baked_value.empty() ) {
        out += "  [BAKED] ";
        out += slangElementType( b.selected );
        out += '(';
        out += b.baked_value;
        out += ')';
    } else {
        out += "  arguments.";
        out += vectorMemberName( b.selected );
        out += '[';
        out += std::to_string( b.index );
        out += ']';
    }
    out += '\n';
}

} // namespace

DslKernel emitKernel( const DslSource& src, const EmitConfig& cfg, SkeletonBackend backend ) {
    if ( src.empty() )
        throw std::runtime_error( "emitKernel: empty DSL source" );
    if ( cfg.kernel_name.empty() )
        throw std::runtime_error( "emitKernel: EmitConfig.kernel_name is empty" );

    ResolvedBindings b = resolveBindings( src, cfg );
    const std::string body = substituteBody( src.body, b );
    SkeletonOutput so = emitSkeleton( backend, cfg.kernel_name, b, cfg, body );

    DslKernel k;
    k.entry_name = cfg.kernel_name;
    k.precision = cfg.ceiling;
    k.source = std::move( so.source );
    k.params = std::move( so.params );
    k.used_vectors = b.used_vectors;
    k.bindings.reserve( b.scalars.size() + b.matrices.size() + b.shared.size() );
    for ( Binding& x : b.scalars ) k.bindings.push_back( std::move( x ) );
    for ( Binding& x : b.matrices ) k.bindings.push_back( std::move( x ) );
    for ( Binding& x : b.shared ) k.bindings.push_back( std::move( x ) );
    k.defines = std::move( so.defines );
    return k;
}

DslKernel emitKernel( const std::string& source_text, const std::string& name,
                      const EmitConfig& cfg, SkeletonBackend backend ) {
    return emitKernel( parseDslSource( source_text, name ), cfg, backend );
}

std::string debugReport( const DslKernel& k ) {
    std::string out;
    out.reserve( k.source.size() + 1024 );

    out += "=== DSL kernel: ";
    out += k.entry_name;
    out += " ===\n";
    out += "generator: phoenix-dsl 0.1.0\n";
    out += "precision profile: ";
    out += precisionCeilingName( k.precision );
    out += "\n\n";

    out += "-- scalar bindings (name -> arguments.<vector>[index])\n";
    for ( const Binding& b : k.bindings )
        if ( !b.is_matrix ) appendBindingLine( out, b );

    out += "\n-- matrix bindings\n";
    for ( const Binding& b : k.bindings )
        if ( b.is_matrix ) appendBindingLine( out, b );

    out += "\n-- kernel params (launch order)\n";
    for ( const ParamSpec& p : k.params ) {
        out += "  ";
        out += p.name;
        out += " : ";
        out += p.slang_type;
        out += "\n";
    }

    out += "\n-- defines (bake set, D-46)\n";
    for ( const auto& [name, value] : k.defines ) {
        out += "  #define ";
        out += name;
        out += ' ';
        out += value;
        out += '\n';
    }

    out += "\n-- emitted source (pre-compile)\n";
    out += k.source;
    return out;
}

} // namespace PHOENIX::DSL
