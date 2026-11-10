/**
 * @file kernel_binding.cpp
 * @brief Translates document kernel blocks into declared DSL sources.
 */

#include "system/definition/kernel_binding.hpp"

#include "dsl/stencil_emitter.hpp"
#include "system/definition/builtin_scalars.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_set>

namespace PHOENIX::System {

namespace {

/**
 * @brief True for the first character of a C identifier.
 * @param[in] c [unsigned char] TODO
 * @return [bool] TODO
 */
bool isIdentStart( unsigned char c ) {
    return std::isalpha( c ) || c == '_';
}

/**
 * @brief True for any subsequent character of a C identifier.
 * @param[in] c [unsigned char] TODO
 * @return [bool] TODO
 */
bool isIdentChar( unsigned char c ) {
    return std::isalnum( c ) || c == '_';
}

/**
 * @brief Wraps a space-diagonal RHS body into the SSFM nonlinear step.
 * Each state component's input is captured before the zeroed compute body writes
 * `out_<m>[i] = rhs`. An `& fft` component advances by the diagonal propagator
 * `psi * exp(dt * rhs / psi)` — the RHS is a rate for the field, and dividing by
 * the field yields the per-cell rate the exponential needs. Every other
 * component takes a first-order Euler step. The division is guarded on an exact
 * zero only (`csub(v, v)` gives a typed complex zero): the quotient is bounded
 * because every surviving term is proportional to the field. A gated component
 * keeps its `#if <guard>` so a compiled-out buffer is never touched.
 * @param[in] doc [const SystemDocument&] TODO
 * @param[in] rhs_body [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string autoNonlinearBody( const SystemDocument& doc, const std::string& rhs_body ) {
    std::string pre;
    std::string post;
    for ( const int mi : doc.stateMatrices() ) {
        const MatrixDecl& m = doc.matrices[(std::size_t)mi];
        const std::string in = "in_" + m.name;
        const std::string out = "out_" + m.name;
        const std::string tmp = "phx_ssfm_in_" + m.name;
        const std::string rate = "phx_ssfm_rate_" + m.name;
        const std::string zero = "csub(" + tmp + ", " + tmp + ")";
        const std::string guard_open = m.only_when ? ( "#if " + *m.only_when + "\n" ) : std::string();
        const std::string guard_close = m.only_when ? std::string( "#endif\n" ) : std::string();
        pre += guard_open + "    var " + tmp + " = " + in + "[i];\n" + guard_close;
        post += guard_open;
        if ( m.fft ) {
            post += "    var " + rate + " = cabs2(" + tmp + ") > 0.0 ? cdiv(" + out + "[i], " + tmp + ") : " + zero + ";\n";
            post += "    " + out + "[i] = cmul(" + tmp + ", cexp(cmul_scalar(" + rate + ", dt)));\n";
        } else {
            post += "    " + out + "[i] = cadd(" + tmp + ", cmul_scalar(" + out + "[i], dt));\n";
        }
        post += guard_close;
    }
    return pre + "\n" + rhs_body + "\n" + post;
}

}

const ScalarCatalog& solverScalarCatalog() {
    static const ScalarCatalog catalog = [] {
        ScalarCatalog c;
        for ( const BuiltinScalar& b : builtinScalars() )
            if ( b.kernel ) c.entries.push_back( { b.name, b.types } );
        const std::vector<DSL::VectorType> i = { DSL::VectorType::Int32 };
        c.entries.push_back( { "n_pumps", i } );
        c.entries.push_back( { "n_pulses", i } );
        c.entries.push_back( { "n_potentials", i } );
        return c;
    }();
    return catalog;
}

std::string rewriteKernelAccessors( const std::string& body ) {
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
            const char q = c;
            const std::size_t close = body.find( q, i + 1 );
            const std::size_t end = close == std::string::npos ? n : close + 1;
            out.append( body, i, end - i );
            i = end;
            continue;
        }
        if ( isIdentStart( static_cast<unsigned char>( c ) ) ) {
            std::size_t j = i + 1;
            while ( j < n && isIdentChar( static_cast<unsigned char>( body[j] ) ) ) ++j;
            const std::string id = body.substr( i, j - i );
            if ( id == "in" || id == "out" ) {
                std::size_t k = j;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                if ( k < n && body[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) ++k;
                    std::size_t m = k;
                    while ( m < n && isIdentChar( static_cast<unsigned char>( body[m] ) ) ) ++m;
                    const std::string target = body.substr( k, m - k );
                    std::size_t t = m;
                    while ( t < n && std::isspace( static_cast<unsigned char>( body[t] ) ) ) ++t;
                    if ( !target.empty() && t < n && body[t] == ')' ) {
                        out += ( id == "out" ) ? "out_" : "in_";
                        out += target;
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

DSL::DslSource dslSourceFromKernelBlock( const SystemDocument& doc, const KernelBlock& block,
                                         const ScalarCatalog& catalog,
                                         const std::string& hamiltonian_stencil ) {
    if ( block.auto_body ) {
        const KernelBlock* compute = doc.kernel( KernelKind::Compute );
        if ( !compute )
            throw std::runtime_error( "kernel binding: 'auto' needs a '-- Kernel --' (compute) block" );
        DSL::DslSource src = dslSourceFromKernelBlock( doc, *compute, catalog, hamiltonian_stencil );

        std::string body = DSL::zeroStencilCalls( rewriteKernelAccessors( compute->body ), hamiltonian_stencil );
        std::vector<std::string> state_buffers;
        state_buffers.reserve( doc.stateMatrices().size() );
        for ( const int mi : doc.stateMatrices() )
            state_buffers.push_back( "in_" + doc.matrices[(std::size_t)mi].name );
        body = DSL::zeroNeighbourReads( body, state_buffers );

        src.body = autoNonlinearBody( doc, body );

        bool has_dt = false;
        for ( const DSL::DeclaredScalar& s : src.scalars )
            if ( s.name == "dt" ) { has_dt = true; break; }
        if ( !has_dt ) {
            if ( const ScalarTypeEntry* dt = catalog.find( "dt" ) )
                src.scalars.push_back( { dt->name, dt->types } );
        }
        return src;
    }

    DSL::DslSource src;
    std::unordered_set<std::string> added;

    if ( block.kind != KernelKind::Compute && DSL::usesStencilFunction( block.body ) )
        throw std::runtime_error( "kernel binding: built-in stencil calls are only valid in the "
                                  "-- Kernel -- (compute) block, not in '" +
                                  std::string( kernelKindName( block.kind ) ) + "'" );

    for ( const BindingDecl& b : block.inputs ) {
        const MatrixDecl* m = doc.matrix( b.name );
        if ( !m ) continue;
        const std::string name = b.accessor ? accessorBindingName( b.name, false ) : b.name;
        if ( !added.insert( name ).second ) continue;
        src.inputs.push_back( { name, m->types, false } );
    }
    for ( const BindingDecl& b : block.outputs ) {
        const MatrixDecl* m = doc.matrix( b.name );
        if ( !m ) continue;
        const std::string name = accessorBindingName( b.name, true );
        if ( !added.insert( name ).second ) continue;
        src.outputs.push_back( { name, m->types, false } );
    }

    const DSL::StencilExpansion expanded =
        DSL::expandStencilCalls( rewriteKernelAccessors( block.body ), hamiltonian_stencil );
    std::unordered_set<std::string> forced( expanded.scalars.begin(), expanded.scalars.end() );

    std::unordered_set<std::string> ids( block.identifiers.begin(), block.identifiers.end() );
    std::unordered_set<std::string> scalar_added;
    for ( const ScalarTypeEntry& e : catalog.entries )
        if ( ( ids.count( e.name ) || forced.count( e.name ) ) && scalar_added.insert( e.name ).second )
            src.scalars.push_back( { e.name, e.types } );

    for ( const ParameterDecl& p : doc.params ) {
        if ( p.type.kind != ScalarKind::Numeric ) continue;
        if ( !ids.count( p.name ) ) continue;
        if ( !scalar_added.insert( p.name ).second ) continue;
        src.scalars.push_back( { p.name, p.type.numeric } );
    }

    for ( const int mi : doc.envelopeMatrices() ) {
        const std::string n = "n_" + doc.matrices[(std::size_t)mi].name;
        if ( !ids.count( n ) ) continue;
        if ( !scalar_added.insert( n ).second ) continue;
        src.scalars.push_back( { n, { DSL::VectorType::Int32 } } );
    }

    src.body = std::move( expanded.body );
    return src;
}

int requiredStencilRadius( const SystemDocument& doc, const std::string& hamiltonian_stencil ) {
    int radius = 1;
    for ( const KernelBlock& k : doc.kernels )
        radius = std::max( radius, DSL::maxStencilRadius( k.body, hamiltonian_stencil ) );
    return radius;
}

namespace {

/**
 * @brief Gate test for a hook matrix input.
 * An unknown guard name keeps the matrix present, matching the default
 * MatrixRegistry::evaluateGate.
 * @param[in] m [const MatrixDecl&] TODO
 * @param[in] guards [const std::map<std::string, int>&] TODO
 * @return [bool] TODO
 */
bool hookMatrixActive( const MatrixDecl& m, const std::map<std::string, int>& guards ) {
    if ( !m.only_when ) return true;
    const auto it = guards.find( *m.only_when );
    return it == guards.end() ? true : it->second != 0;
}

}

void applySummationHook( const SystemDocument& doc, const ScalarCatalog& catalog,
                         const std::map<std::string, int>& guard_defines,
                         const std::string& component, DSL::SummationOptions& opts ) {
    if ( component.empty() || !doc.summation || doc.summation->body.empty() ) return;

    if ( DSL::usesStencilFunction( doc.summation->body ) )
        throw std::runtime_error( "kernel binding: built-in stencil calls are not valid in the "
                                  "-- Summation Hook -- (they are only valid in -- Kernel --)" );

    const SummationHook& hook = *doc.summation;
    opts.hook_body = hook.body;
    opts.hook_target = component;
    opts.hook_inputs.clear();
    opts.hook_scalars.clear();

    std::unordered_set<std::string> added;
    for ( const BindingDecl& b : hook.bindings ) {
        const MatrixDecl* m = doc.matrix( b.name );
        if ( !m ) continue;
        if ( b.accessor && b.name == component ) continue;
        if ( b.accessor && b.is_output ) continue;
        const std::string name = b.accessor ? ( "in_" + b.name ) : b.name;
        if ( !added.insert( name ).second ) continue;
        if ( !hookMatrixActive( *m, guard_defines ) ) continue;
        opts.hook_inputs.push_back( { name, m->types } );
    }

    std::unordered_set<std::string> ids( hook.identifiers.begin(), hook.identifiers.end() );
    std::unordered_set<std::string> scalar_added;
    for ( const ScalarTypeEntry& e : catalog.entries )
        if ( ids.count( e.name ) && scalar_added.insert( e.name ).second )
            opts.hook_scalars.push_back( { e.name, e.types } );
    for ( const ParameterDecl& p : doc.params ) {
        if ( p.type.kind != ScalarKind::Numeric ) continue;
        if ( !ids.count( p.name ) ) continue;
        if ( !scalar_added.insert( p.name ).second ) continue;
        opts.hook_scalars.push_back( { p.name, p.type.numeric } );
    }
}

}
