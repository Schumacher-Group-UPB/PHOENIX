/**
 * @file system_parser_validate.cpp
 * @brief Parser synthesis, index building and cross-reference validation of a parsed `.system` document.
 */

#include "system/definition/detail/parser_internal.hpp"

#include "dsl/stencil_emitter.hpp"
#include "system/definition/builtin_scalars.hpp"
#include "system/definition/formula_eval.hpp"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace PHOENIX::System::detail {

bool Parser::symbolExists( const std::string& name ) const {
    const SystemDocument& doc = result_.document;
    return doc.findParameter( name ) >= 0 || doc.findMatrix( name ) >= 0
        || doc.findGuard( name ) >= 0;
}

void Parser::validateExprSymbols( const ExprAst& e, const std::string& where ) {
    switch ( e.kind ) {
        case ExprAst::Kind::Identifier:
        case ExprAst::Kind::Empty:
        case ExprAst::Kind::NotEmpty:
        case ExprAst::Kind::Present:
            if ( !symbolExists( e.text ) )
                error( e.line, 1, where + ": unknown identifier '" + e.text + "'" );
            break;
        case ExprAst::Kind::Number:
            break;
        case ExprAst::Kind::Unary:
        case ExprAst::Kind::Binary:
        case ExprAst::Kind::Call:
            for ( const ExprAst& c : e.children ) validateExprSymbols( c, where );
            break;
    }
}

void Parser::validate() {
    validateKernelSet();
    validateParameters();
    validateMatrices();
    for ( const GuardDecl& g : result_.document.guards ) validateExprSymbols( g.expr, "guard '" + g.name + "'" );
    validateBodies();
}

void Parser::validateKernelSet() {
    const SystemDocument& doc = result_.document;
    bool has_compute = false;
    int ssfm_count = 0;
    int first_ssfm_line = 0;
    for ( const KernelBlock& k : doc.kernels ) {
        if ( k.kind == KernelKind::Compute ) has_compute = true;
        else {
            if ( first_ssfm_line == 0 ) first_ssfm_line = k.line;
            ++ssfm_count;
        }
    }
    if ( !has_compute ) error( 1, 1, "missing required '-- Kernel --' (compute) block" );
    if ( ssfm_count > 0 && ssfm_count < 3 )
        error( first_ssfm_line, 1, "SSFM blocks must be declared all three (Linear/Nonlinear/Independent) or none" );

    const KernelBlock* auto_block = nullptr;
    for ( const KernelBlock& k : doc.kernels )
        if ( k.auto_body ) auto_block = &k;
    if ( auto_block ) {
        const KernelBlock* compute = doc.kernel( KernelKind::Compute );
        if ( compute ) {
            for ( const int mi : doc.stateMatrices() ) {
                const std::string& name = doc.matrices[(std::size_t)mi].name;
                bool assigned = false;
                for ( const BindingDecl& b : compute->outputs )
                    if ( b.name == name ) { assigned = true; break; }
                if ( !assigned )
                    error( auto_block->line, 1,
                           "kernel 'ssfm-nonlinear' ('auto'): the '-- Kernel --' block never assigns out(" + name +
                               "), so the derived nonlinear step has no right-hand side for that state" );
            }
        }
    }
}

void Parser::validateMatrices() {
    const SystemDocument& doc = result_.document;
    for ( const MatrixDecl& m : doc.matrices ) {
        if ( m.envelope && m.role == MatrixRole::State )
            error( m.line, 1, "matrix '" + m.name + "' cannot be both '& state' and '& envelope' (a state is never an envelope)" );
        if ( m.role == MatrixRole::State
             && std::any_of( m.types.begin(), m.types.end(), []( DSL::VectorType t ) {
                    return t != DSL::VectorType::Complex32 && t != DSL::VectorType::Complex64;
                } ) )
            error( m.line, 1, "state matrix '" + m.name + "' must be complex (complex64 | complex32): the solver stores "
                              "and integrates every state component as complex" );
        if ( m.only_when && !doc.guard( *m.only_when ) )
            error( m.line, 1, "matrix '" + m.name + "' references unknown guard '" + *m.only_when + "'" );
        if ( m.fft_mask && doc.findMatrix( *m.fft_mask ) < 0 )
            error( m.line, 1, "matrix '" + m.name + "' references unknown fft mask '" + *m.fft_mask + "'" );
        if ( m.fft_target && doc.findMatrix( *m.fft_target ) < 0 )
            error( m.line, 1, "fft spectrum slot '" + m.name + "' references unknown matrix '" + *m.fft_target + "'" );
        if ( m.error_exclude && m.role != MatrixRole::State )
            error( m.line, 1, "matrix '" + m.name + "' uses '& error_exclude' but is not a '& state' matrix" );
        if ( m.envelope && m.fft )
            error( m.line, 1, "matrix '" + m.name + "' cannot be both '& envelope' and '& fft'" );
        for ( const InitLayer& l : m.init ) {
            if ( l.kind == InitKind::Copy && doc.findMatrix( l.arg ) < 0 )
                error( l.line, 1, "matrix '" + m.name + "' copies from unknown matrix '" + l.arg + "'" );
            if ( l.kind == InitKind::Envelope && !l.arg.empty() && !doc.isEnvelopeMatrix( l.arg ) )
                error( l.line, 1, "matrix '" + m.name + "' initializes from unknown envelope slot '" + l.arg + "'" );
            if ( l.kind == InitKind::Random && !l.scale.empty() ) {
                const ParameterDecl* sp = doc.parameter( l.scale );
                if ( !sp )
                    error( l.line, 1, "matrix '" + m.name + "' scales its noise by unknown parameter '" + l.scale + "'" );
                else if ( sp->type.kind != ScalarKind::Numeric )
                    error( l.line, 1, "matrix '" + m.name + "' scales its noise by non-numeric parameter '" + l.scale + "'" );
            }
        }
    }

    std::vector<std::pair<std::string, int>> seen;
    for ( const MatrixDecl& m : doc.matrices ) {
        const std::string& name = m.fileName();
        bool dup = false;
        for ( const auto& [n, line] : seen )
            if ( n == name ) { dup = true; break; }
        if ( dup )
            error( m.line, 1, "file name '" + name + "' is declared by more than one matrix" );
        else
            seen.emplace_back( name, m.line );
    }
}

void Parser::validateParameters() {
    const SystemDocument& doc = result_.document;
    for ( std::size_t pi = 0; pi < doc.params.size(); ++pi ) {
        const ParameterDecl& p = doc.params[pi];
        if ( p.name == "dt_default"
             && ( p.type.kind != ScalarKind::Numeric
                  || ( !p.type.numeric.empty() && ( p.type.primary() == DSL::VectorType::Complex64
                                                    || p.type.primary() == DSL::VectorType::Complex32 ) ) ) )
            error( p.line, 1, "'dt_default' is the reserved default-timestep parameter and must be real (float64)" );
        if ( !p.derived_formula ) continue;
        forEachFormulaIdentifier( *p.derived_formula, [&]( const ExprAst& id ) {
            if ( id.text == "t" || id.text == "dt" || id.text == "t_max" || id.text == "w" ) {
                error( p.line, 1, "derived parameter '" + p.name + "': '" + id.text
                                      + "' changes during a run; derived parameters are evaluated at setup and "
                                        "after edits, not per step" );
                return;
            }
            if ( isBuiltinScalar( id.text ) ) return;
            const int j = doc.findParameter( id.text );
            if ( j < 0 )
                error( p.line, 1, "derived parameter '" + p.name + "': unknown identifier '" + id.text
                                      + "' (neither a built-in scalar nor a declared parameter)" );
            else if ( (std::size_t)j >= pi )
                error( p.line, 1, "derived parameter '" + p.name + "': '" + id.text
                                      + "' is declared later (formulas evaluate in declaration order)" );
        } );
    }
}

void Parser::validateBodies() {
    SystemDocument& doc = result_.document;
    const auto check_bindings = [&]( const std::vector<BindingDecl>& bindings, const std::string& where ) {
        for ( const BindingDecl& b : bindings ) {
            const int mi = doc.findMatrix( b.name );
            if ( mi < 0 ) {
                error( b.line, 1, where + ": unknown matrix '" + b.name + "'" );
            } else if ( doc.matrices[(std::size_t)mi].role != MatrixRole::State ) {
                error( b.line, 1, where + ": '" + std::string( b.is_output ? "out" : "in" ) + "(" + b.name
                                      + ")' is only valid for a state matrix" );
            }
        }
    };
    const auto add_bare = [&]( std::vector<BindingDecl>& bindings, const std::vector<std::string>& ids ) {
        for ( const std::string& id : ids ) {
            if ( doc.findMatrix( id ) < 0 ) continue;
            bool present = false;
            for ( const BindingDecl& b : bindings )
                if ( b.name == id ) { present = true; break; }
            if ( present ) continue;
            BindingDecl b;
            b.name = id;
            b.is_output = false;
            bindings.push_back( std::move( b ) );
        }
    };

    for ( KernelBlock& k : doc.kernels ) {
        const std::string where = std::string( "kernel '" ) + kernelKindName( k.kind ) + "'";
        check_bindings( k.inputs, where );
        check_bindings( k.outputs, where );
        std::vector<std::string> ids;
        std::vector<BindingDecl> in, out;
        scanBody( k.body, k.line + 1, in, out, ids );
        if ( k.kind != KernelKind::Compute )
            for ( const std::string& id : ids )
                if ( DSL::isStencilFunction( id ) )
                    error( k.line, 1, where + ": built-in stencil '" + id +
                                          "' is only valid in the -- Kernel -- block" );
        for ( const std::string& id : ids ) {
            const int mi = doc.findMatrix( id );
            if ( mi >= 0 && doc.matrices[(std::size_t)mi].role == MatrixRole::State )
                error( k.line, 1, where + ": state matrix '" + id + "' must be accessed with in()/out()" );
        }
        add_bare( k.inputs, ids );
        std::unordered_set<std::string> seen;
        k.scalars.clear();
        k.identifiers.clear();
        std::unordered_set<std::string> seen_ids;
        for ( const std::string& id : ids ) {
            if ( seen_ids.insert( id ).second ) k.identifiers.push_back( id );
            if ( doc.findParameter( id ) >= 0 && seen.insert( id ).second ) k.scalars.push_back( id );
        }
    }
    if ( doc.summation ) {
        check_bindings( doc.summation->bindings, "summation hook" );
        std::vector<std::string> ids;
        std::vector<BindingDecl> in, out;
        scanBody( doc.summation->body, doc.summation->line + 1, in, out, ids );
        for ( const std::string& id : ids )
            if ( DSL::isStencilFunction( id ) )
                error( doc.summation->line, 1, "summation hook: built-in stencil '" + id +
                                                   "' is only valid in the -- Kernel -- block" );
        for ( const std::string& id : ids ) {
            const int mi = doc.findMatrix( id );
            if ( mi >= 0 && doc.matrices[(std::size_t)mi].role == MatrixRole::State )
                error( doc.summation->line, 1, "summation hook: state matrix '" + id + "' must be accessed with in()/out()" );
        }
        add_bare( doc.summation->bindings, ids );
    }
}

void Parser::synthesizeEnvelopeAmplitudes() {
    SystemDocument& doc = result_.document;
    std::vector<MatrixDecl> synth;
    for ( const MatrixDecl& env : doc.matrices ) {
        if ( !env.envelope ) continue;
        for ( const char* suffix : { "_amp", "_amp_next" } ) {
            const std::string name = env.name + suffix;
            if ( matrix_line_.count( name ) ) {
                error( env.line, 1, "matrix '" + name + "' is synthesized from the '& envelope' declaration of '"
                                        + env.name + "' and must not be declared by hand" );
                continue;
            }
            MatrixDecl d;
            d.name = name;
            d.types = { DSL::VectorType::Complex64, DSL::VectorType::Complex32 };
            d.role = MatrixRole::Auxiliary;
            d.default_text = "0.0";
            d.line = env.line;
            synth.push_back( std::move( d ) );
            matrix_line_[name] = env.line;
        }
    }
    for ( MatrixDecl& d : synth ) doc.matrices.push_back( std::move( d ) );
}

void Parser::synthesizeFftSpectra() {
    SystemDocument& doc = result_.document;
    std::vector<MatrixDecl> synth;
    for ( const MatrixDecl& owner : doc.matrices ) {
        if ( !owner.fft ) continue;
        const std::string name = owner.name + "_fft";
        if ( matrix_line_.count( name ) ) {
            error( owner.line, 1, "matrix '" + name + "' is synthesized from the '& fft' declaration of '"
                                      + owner.name + "' and must not be declared by hand" );
            continue;
        }
        MatrixDecl d;
        d.name = name;
        d.types = { DSL::VectorType::Complex64, DSL::VectorType::Complex32 };
        d.role = MatrixRole::Auxiliary;
        d.output = true;
        d.fft_target = owner.name;
        d.only_when = owner.only_when;
        d.label = owner.label.empty() ? name : owner.label + " FFT";
        d.line = owner.line;
        synth.push_back( std::move( d ) );
        matrix_line_[name] = owner.line;
    }
    for ( MatrixDecl& d : synth ) doc.matrices.push_back( std::move( d ) );
}

void Parser::buildIndexes() {
    SystemDocument& doc = result_.document;
    doc.param_index.clear();
    doc.matrix_index.clear();
    doc.guard_index.clear();
    doc.observable_index.clear();
    for ( std::size_t i = 0; i < doc.params.size(); ++i ) doc.param_index.emplace( doc.params[i].name, (int)i );
    for ( std::size_t i = 0; i < doc.matrices.size(); ++i ) doc.matrix_index.emplace( doc.matrices[i].name, (int)i );
    for ( std::size_t i = 0; i < doc.guards.size(); ++i ) doc.guard_index.emplace( doc.guards[i].name, (int)i );
    for ( std::size_t i = 0; i < doc.observables.size(); ++i )
        doc.observable_index.emplace( doc.observables[i].name, (int)i );
}

}
