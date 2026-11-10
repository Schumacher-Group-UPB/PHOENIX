/**
 * @file builtin_scalars.cpp
 * @brief The system-agnostic built-in scalar table and its name index.
 */

#include "system/definition/builtin_scalars.hpp"

#include <unordered_map>

#include "system/system_parameters.hpp"

namespace PHOENIX::System {

const std::vector<BuiltinScalar>& builtinScalars() {
    using S = SystemParameters;
    using V = ParamValue;
    static const std::vector<DSL::VectorType> f = { DSL::VectorType::Float64, DSL::VectorType::Float32 };
    static const std::vector<DSL::VectorType> fd = { DSL::VectorType::Float64 };
    static const std::vector<DSL::VectorType> cx = { DSL::VectorType::Complex64, DSL::VectorType::Complex32 };
    static const std::vector<DSL::VectorType> i = { DSL::VectorType::Int32 };
    static const std::vector<BuiltinScalar> table = {
        { "N_c", i, false, []( const S& s ) { return V{ (Type::real)s.p.N_c }; } },
        { "N_r", i, false, []( const S& s ) { return V{ (Type::real)s.p.N_r }; } },
        { "N2",  i, false, []( const S& s ) { return V{ (Type::real)s.p.N2 }; } },
        { "m2_over_dx2_p_dy2", f, true, []( const S& s ) { return V{ s.p.m2_over_dx2_p_dy2 }; } },
        { "one_over_dy2",      f, true, []( const S& s ) { return V{ s.p.one_over_dy2 }; } },
        { "one_over_dx2",      f, true, []( const S& s ) { return V{ s.p.one_over_dx2 }; } },
        { "dx",                f, true, []( const S& s ) { return V{ s.p.dx }; } },
        { "dy",                f, true, []( const S& s ) { return V{ s.p.dy }; } },
        { "dV",                f, true, []( const S& s ) { return V{ s.p.dV }; } },
        { "half_i",            cx, true, []( const S& ) { return V{ Type::complex( 0.0, 0.5 ) }; } },
        { "w",                 f, true, nullptr },
        { "L_x",               f, true, []( const S& s ) { return V{ s.p.L_x }; } },
        { "L_y",               f, true, []( const S& s ) { return V{ s.p.L_y }; } },
        { "dt",                f, true, []( const S& s ) { return V{ s.p.dt }; } },
        { "t",                 f, false, []( const S& s ) { return V{ s.p.t }; } },
        { "t_max",             f, false, []( const S& s ) { return V{ s.t_max }; } },
        { "minus_i",           cx, true, []( const S& ) { return V{ Type::complex( 0.0, -1.0 ) }; } },
        { "imag_unit",         cx, true, []( const S& ) { return V{ Type::complex( 0.0, 1.0 ) }; } },
        { "pi",                f, false, []( const S& ) { return V{ Type::real( 3.14159265358979323846 ) }; } },
        { "h_bar",             fd, false, []( const S& ) { return V{ Type::real( SI::h_bar ) }; } }, ///< [J s]
        { "m_e",               fd, false, []( const S& ) { return V{ Type::real( SI::m_e ) }; } },   ///< [kg]
        { "e_e",               fd, false, []( const S& ) { return V{ Type::real( SI::e_e ) }; } },   ///< [C]
    };
    return table;
}

const BuiltinScalar* findBuiltinScalar( const std::string& name ) {
    static const std::unordered_map<std::string, const BuiltinScalar*> index = [] {
        std::unordered_map<std::string, const BuiltinScalar*> m;
        for ( const BuiltinScalar& b : builtinScalars() ) m.emplace( b.name, &b );
        return m;
    }();
    const auto it = index.find( name );
    return it == index.end() ? nullptr : it->second;
}

}
