// The generic system-value store: access, derived-formula evaluation and the
// noise-field (`& regen`) helpers that read it.
//
// Kept apart from system_registry.cpp (argv / envelope / guard plumbing) so a
// host-only consumer — the registry test — can link the store without the
// envelope and guard machinery.

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>

#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/builtin_scalars.hpp"
#include "system/definition/formula_eval.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

namespace {

bool isComplexType( DSL::VectorType t ) {
    return t == DSL::VectorType::Complex64 || t == DSL::VectorType::Complex32;
}

// A numeric system value as a double (0 when absent or non-numeric).
double numericValue( const ParamValue& v ) {
    if ( const auto* r = std::get_if<Type::real>( &v ) ) return (double)*r;
    if ( const auto* i = std::get_if<int>( &v ) ) return (double)*i;
    if ( const auto* b = std::get_if<bool>( &v ) ) return *b ? 1.0 : 0.0;
    return 0.0;
}

// The scale parameter named by a matrix's `& init random ... scale <param>`
// layer, or nullptr when it names none.
const std::string* regenScaleParameter( const System::MatrixDecl& m ) {
    for ( const System::InitLayer& l : m.init )
        if ( l.kind == System::InitKind::Random && !l.scale.empty() ) return &l.scale;
    return nullptr;
}

} // namespace

ParamValue SystemParameters::systemValue( const std::string& name ) const {
    const auto it = system_values.find( name );
    if ( it != system_values.end() ) return it->second;
    return ParamValue{ Type::real( 0 ) };
}

bool SystemParameters::hasSystemValue( const std::string& name ) const {
    return system_values.find( name ) != system_values.end();
}

void SystemParameters::setSystemValue( const std::string& name, const ParamValue& v ) {
    // Before the first evaluation the grid built-ins are unresolved; the argv
    // constructor evaluates the formulas once everything is in place.
    if ( !derived_formulas_ready_ ) {
        system_values[name] = v;
        return;
    }
    // Transactional: a value whose derived formulas cannot be evaluated (e.g. a
    // division by a new zero turning a real formula complex) is rejected, and
    // the previous base AND derived values are restored.
    std::unordered_map<std::string, ParamValue> previous = system_values;
    system_values[name] = v;
    try {
        evaluateDerivedFormulas();
    } catch ( const std::exception& ex ) {
        system_values = std::move( previous );
        PHOENIX::print::error( std::string( "Rejected the new value of '" ) + name + "' (previous value kept): " + ex.what() );
    }
}

ParamValue SystemParameters::resolveIdentifier( const std::string& name ) const {
    // Built-ins first (grid geometry, time, constants); the parser rejects a
    // declared parameter that would shadow one.
    if ( const System::BuiltinScalar* b = System::findBuiltinScalar( name ); b && b->get )
        return b->get( *this );
    // Declared system parameters, including already-evaluated derived ones.
    const auto it = system_values.find( name );
    if ( it != system_values.end() ) return it->second;
    throw std::runtime_error( "unknown identifier '" + name + "'" );
}

void SystemParameters::evaluateDerivedFormulas() {
    const System::SystemDocument& doc = System::activeDocument();
    const System::FormulaResolver resolve = [this]( const std::string& name ) -> System::FormulaValue {
        const ParamValue v = resolveIdentifier( name );
        if ( const auto* c = std::get_if<Type::complex>( &v ) ) return std::complex<double>( c->real(), c->imag() );
        if ( std::holds_alternative<std::string>( v ) )
            throw std::runtime_error( "identifier '" + name + "' is a string, not a number" );
        return numericValue( v );
    };
    // Declaration order: the parser guarantees a formula only references
    // built-ins and EARLIER parameters, so one pass resolves every value.
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( !d.derived_formula ) continue;
        try {
            const System::FormulaValue value = System::evaluateFormula( *d.derived_formula, resolve );
            if ( !d.type.numeric.empty() && isComplexType( d.type.primary() ) ) {
                const std::complex<double> c = System::isComplex( value )
                                                   ? std::get<std::complex<double>>( value )
                                                   : std::complex<double>( std::get<double>( value ), 0.0 );
                system_values[d.name] = ParamValue{ Type::complex( c.real(), c.imag() ) };
            } else if ( const auto* c = std::get_if<std::complex<double>>( &value ) ) {
                if ( c->imag() != 0.0 )
                    throw std::runtime_error( "the formula is complex-valued but the parameter is declared real "
                                              "(declare it 'complex64 | complex32')" );
                system_values[d.name] = ParamValue{ (Type::real)c->real() };
            } else {
                system_values[d.name] = ParamValue{ (Type::real)std::get<double>( value ) };
            }
        } catch ( const std::exception& ex ) {
            throw std::runtime_error( "Cannot evaluate derived parameter '" + d.name + "': " + ex.what() );
        }
    }
}

bool SystemParameters::evaluateStochastic() const {
    const System::SystemDocument& doc = System::activeDocument();
    for ( const System::MatrixDecl& m : doc.matrices ) {
        if ( !m.regen ) continue;
        if ( const std::string* scale = regenScaleParameter( m ) ) {
            if ( numericValue( systemValue( *scale ) ) != 0.0 ) return true;
        } else if ( !m.only_when || guardValue( *m.only_when ) != 0 ) {
            return true;
        }
    }
    return false;
}

Type::real SystemParameters::regenScale( const std::string& matrix ) const {
    const System::MatrixDecl* m = System::activeDocument().matrix( matrix );
    if ( !m ) return Type::real( 1 );
    const std::string* scale = regenScaleParameter( *m );
    return scale ? (Type::real)numericValue( systemValue( *scale ) ) : Type::real( 1 );
}

} // namespace PHOENIX
