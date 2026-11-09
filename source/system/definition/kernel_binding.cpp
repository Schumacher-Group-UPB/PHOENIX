#include "system/definition/kernel_binding.hpp"

#include "dsl/stencil_emitter.hpp"
#include "system/definition/builtin_scalars.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_set>

namespace PHOENIX::System {

namespace {

bool isIdentStart( unsigned char c ) {
    return std::isalpha( c ) || c == '_';
}
bool isIdentChar( unsigned char c ) {
    return std::isalnum( c ) || c == '_';
}

/**
 * @brief Wrap a space-diagonal RHS body into the SSFM nonlinear step.
 *
 * The generated body captures each state component's input first, runs the
 * (zeroed) compute body – which writes `out_<m>[i] = rhs` – and then advances
 * the state from it:
 *   - a `& fft` component (wavefunction) is advanced by the *diagonal*
 *     propagator `psi * exp(dt * rhs / psi)`: the compute RHS is a rate for the
 *     field, so dividing by the field yields the per-cell rate the exponential
 *     needs (every surviving term is proportional to the field);
 *   - every other component (reservoir) takes a first-order Euler step, exactly
 *     like the hand-written SSFM blocks.
 * The per-component `#if <guard>` of a gated matrix is preserved, so a
 * component compiled out never touches its (unallocated) buffer.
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
        const std::string zero = "csub(" + tmp + ", " + tmp + ")"; // typed complex zero
        const std::string guard_open = m.only_when ? ( "#if " + *m.only_when + "\n" ) : std::string();
        const std::string guard_close = m.only_when ? std::string( "#endif\n" ) : std::string();
        pre += guard_open + "    var " + tmp + " = " + in + "[i];\n" + guard_close;
        post += guard_open;
        if ( m.fft ) {
            // rhs / psi. The quotient is bounded (every surviving term is
            // proportional to the field), so a tiny field is harmless; only an
            // exact zero needs the guard, and there the update is zero anyway.
            post += "    var " + rate + " = cabs2(" + tmp + ") > 0.0 ? cdiv(" + out + "[i], " + tmp + ") : " + zero + ";\n";
            post += "    " + out + "[i] = cmul(" + tmp + ", cexp(cmul_scalar(" + rate + ", dt)));\n";
        } else {
            post += "    " + out + "[i] = cadd(" + tmp + ", cmul_scalar(" + out + "[i], dt));\n";
        }
        post += guard_close;
    }
    return pre + "\n" + rhs_body + "\n" + post;
}

} // namespace

const ScalarCatalog& solverScalarCatalog() {
    // The kernel-visible built-ins (builtin_scalars.hpp) in table order, then
    // the legacy envelope-count tail the retired `kernels/dsl/*.dsl` copies
    // still reference. Every physics scalar is declared by the system document
    // and added per kernel by dslSourceFromKernelBlock(). `w` is always baked
    // per stage; the rest are vector-loaded (or baked under -bake).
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
    // `-- Kernel SSFM Nonlinear -- auto`: derive the step from the compute
    // block. Every non-diagonal contribution (a built-in stencil call, or a
    // hand-written neighbour read of a state buffer) becomes a typed zero,
    // leaving the space-diagonal RHS, which autoNonlinearBody() advances.
    if ( block.auto_body ) {
        const KernelBlock* compute = doc.kernel( KernelKind::Compute );
        if ( !compute )
            throw std::runtime_error( "kernel binding: 'auto' needs a '-- Kernel --' (compute) block" );
        // Reuse the compute block's binding/scalar resolution (inputs, outputs,
        // parameters), then replace its expanded body with the zeroed one.
        DSL::DslSource src = dslSourceFromKernelBlock( doc, *compute, catalog, hamiltonian_stencil );

        std::string body = DSL::zeroStencilCalls( rewriteKernelAccessors( compute->body ), hamiltonian_stencil );
        std::vector<std::string> state_buffers;
        state_buffers.reserve( doc.stateMatrices().size() );
        for ( const int mi : doc.stateMatrices() )
            state_buffers.push_back( "in_" + doc.matrices[(std::size_t)mi].name );
        body = DSL::zeroNeighbourReads( body, state_buffers );

        src.body = autoNonlinearBody( doc, body );

        // The generated propagation line reads `dt`; declare it unless the
        // compute body already did.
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

    // Built-in stencils are only safe in the RK compute kernel: the SSFM blocks
    // are full-grid kernels with no halo (a stencil would read out of bounds)
    // and the summation hook is sliced per component by the emitter.
    if ( block.kind != KernelKind::Compute && DSL::usesStencilFunction( block.body ) )
        throw std::runtime_error( "kernel binding: built-in stencil calls are only valid in the "
                                  "-- Kernel -- (compute) block, not in '" +
                                  std::string( kernelKindName( block.kind ) ) + "'" );

    // Inputs: accessors become `in_<m>`, bare references keep the matrix name.
    for ( const BindingDecl& b : block.inputs ) {
        const MatrixDecl* m = doc.matrix( b.name );
        if ( !m ) continue;
        const std::string name = b.accessor ? accessorBindingName( b.name, false ) : b.name;
        if ( !added.insert( name ).second ) continue;
        src.inputs.push_back( { name, m->types, false } );
    }
    // Outputs: always accessors, bound as `out_<m>`.
    for ( const BindingDecl& b : block.outputs ) {
        const MatrixDecl* m = doc.matrix( b.name );
        if ( !m ) continue;
        const std::string name = accessorBindingName( b.name, true );
        if ( !added.insert( name ).second ) continue;
        src.outputs.push_back( { name, m->types, false } );
    }

    // Built-in stencil calls are macro-like: expand them to plain accessor text
    // BEFORE the emitter sees the body, so the fused-RK `in_<c>[...]` rewrite
    // (and the sequential path) compile the same expression a hand-written body
    // would. The expansion reports the built-in scalars it introduced; declare
    // those in catalog order alongside the names the body already mentions.
    const DSL::StencilExpansion expanded =
        DSL::expandStencilCalls( rewriteKernelAccessors( block.body ), hamiltonian_stencil );
    std::unordered_set<std::string> forced( expanded.scalars.begin(), expanded.scalars.end() );

    // Scalars: every catalog entry the body references, in catalog order.
    std::unordered_set<std::string> ids( block.identifiers.begin(), block.identifiers.end() );
    std::unordered_set<std::string> scalar_added;
    for ( const ScalarTypeEntry& e : catalog.entries )
        if ( ( ids.count( e.name ) || forced.count( e.name ) ) && scalar_added.insert( e.name ).second )
            src.scalars.push_back( { e.name, e.types } );

    // Every system-declared parameter the body references (base or derived,
    // e.g. gpscalar's `g_c` / `m_eff_scaled`, nlse2d's `g` / `m`) is declared
    // from the document with its declared precision union, in declaration
    // order; KernelRuntime::scalarValue() resolves its value from the generic
    // system-value store. The parser rejects a parameter that shadows a
    // built-in, so the two sets never collide.
    for ( const ParameterDecl& p : doc.params ) {
        if ( p.type.kind != ScalarKind::Numeric ) continue;
        if ( !ids.count( p.name ) ) continue;
        if ( !scalar_added.insert( p.name ).second ) continue;
        src.scalars.push_back( { p.name, p.type.numeric } );
    }

    // Every `& envelope` matrix gets a synthesized Int32 `n_<slot>` count scalar,
    // resolved at codegen by KernelRuntime::scalarValue(). Declared only when the
    // body references it.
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
    int radius = 1; // the historical radius-1 assumption when no built-in stencil is used
    for ( const KernelBlock& k : doc.kernels )
        radius = std::max( radius, DSL::maxStencilRadius( k.body, hamiltonian_stencil ) );
    return radius;
}

namespace {

// A hook matrix input is declared only when the matrix is allocated. The guard
// map is authoritative; an unknown guard keeps the matrix present (the same
// default MatrixRegistry::evaluateGate uses).
bool hookMatrixActive( const MatrixDecl& m, const std::map<std::string, int>& guards ) {
    if ( !m.only_when ) return true;
    const auto it = guards.find( *m.only_when );
    return it == guards.end() ? true : it->second != 0;
}

} // namespace

void applySummationHook( const SystemDocument& doc, const ScalarCatalog& catalog,
                         const std::map<std::string, int>& guard_defines,
                         const std::string& component, DSL::SummationOptions& opts ) {
    if ( component.empty() || !doc.summation || doc.summation->body.empty() ) return;

    // The hook is sliced per component and runs after the fused stage tiles; a
    // built-in stencil there has no valid halo/tile semantics. Reject it
    // instead of emitting something that silently reads the wrong buffer.
    if ( DSL::usesStencilFunction( doc.summation->body ) )
        throw std::runtime_error( "kernel binding: built-in stencil calls are not valid in the "
                                  "-- Summation Hook -- (they are only valid in -- Kernel --)" );

    const SummationHook& hook = *doc.summation;
    opts.hook_body = hook.body;
    opts.hook_target = component;
    opts.hook_inputs.clear();
    opts.hook_scalars.clear();

    // Extra matrix inputs: `in(<other state>)` -> in_<other>, bare auxiliary
    // references keep their name. `in`/`out` of the target itself bind to the
    // kernel's own input/output and are not extra inputs; `out(<other>)` cannot
    // be served by a per-component kernel and is ignored here (the emitter
    // throws if such a statement survives selection).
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

    // Scalars: every catalog entry the hook body references, in catalog order,
    // then every declared numeric parameter it references, in declaration order
    // (the same rule dslSourceFromKernelBlock() applies to a kernel body).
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

} // namespace PHOENIX::System
