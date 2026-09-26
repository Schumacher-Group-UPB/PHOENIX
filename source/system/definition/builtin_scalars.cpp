#include "system/definition/builtin_scalars.hpp"

#include <unordered_map>

#include "system/system_parameters.hpp"

namespace PHOENIX::System {

const std::vector<BuiltinScalar>& builtinScalars() {
    // Catalog order: the kernel-visible entries keep the relative order the
    // solver catalog has always declared them in. The values are the
    // solver-computed quantities calculateAuto() derives from --N / --L, the
    // time state, and fixed constants.
    using S = SystemParameters;
    using V = ParamValue;
    static const std::vector<DSL::VectorType> f = { DSL::VectorType::Float64, DSL::VectorType::Float32 };
    static const std::vector<DSL::VectorType> fd = { DSL::VectorType::Float64 };
    static const std::vector<DSL::VectorType> cx = { DSL::VectorType::Complex64, DSL::VectorType::Complex32 };
    static const std::vector<DSL::VectorType> i = { DSL::VectorType::Int32 };
    static const std::vector<BuiltinScalar> table = {
        // Grid extent (formula/guard only; kernels use row_stride/stage_stride).
        { "N_c", i, false, []( const S& s ) { return V{ (Type::real)s.p.N_c }; } },
        { "N_r", i, false, []( const S& s ) { return V{ (Type::real)s.p.N_r }; } },
        { "N2",  i, false, []( const S& s ) { return V{ (Type::real)s.p.N2 }; } },
        // Geometry and the derived finite-difference spacing terms.
        { "m2_over_dx2_p_dy2", f, true, []( const S& s ) { return V{ s.p.m2_over_dx2_p_dy2 }; } },
        { "one_over_dy2",      f, true, []( const S& s ) { return V{ s.p.one_over_dy2 }; } },
        { "one_over_dx2",      f, true, []( const S& s ) { return V{ s.p.one_over_dx2 }; } },
        { "dx",                f, true, []( const S& s ) { return V{ s.p.dx }; } },
        { "dy",                f, true, []( const S& s ) { return V{ s.p.dy }; } },
        { "dV",                f, true, []( const S& s ) { return V{ s.p.dV }; } },
        { "half_i",            cx, true, []( const S& ) { return V{ Type::complex( 0.0, 0.5 ) }; } },
        // The stage abscissa: baked per stage by the emitter, never resolved.
        { "w",                 f, true, nullptr },
        { "L_x",               f, true, []( const S& s ) { return V{ s.p.L_x }; } },
        { "L_y",               f, true, []( const S& s ) { return V{ s.p.L_y }; } },
        // Time. `t` / `t_max` are runtime-only (never baked) and not declared
        // for kernel bodies.
        { "dt",                f, true, []( const S& s ) { return V{ s.p.dt }; } },
        { "t",                 f, false, []( const S& s ) { return V{ s.p.t }; } },
        { "t_max",             f, false, []( const S& s ) { return V{ s.t_max }; } },
        // Constants.
        { "minus_i",           cx, true, []( const S& ) { return V{ Type::complex( 0.0, -1.0 ) }; } },
        { "imag_unit",         cx, true, []( const S& ) { return V{ Type::complex( 0.0, 1.0 ) }; } },
        { "pi",                f, false, []( const S& ) { return V{ Type::real( 3.14159265358979323846 ) }; } },
        // Universal SI constants (formula/guard only; see System::SI). The
        // scaled solver-unit quantities (h_bar_s, m_eff, ...) are declared by
        // the system file instead.
        { "h_bar",             fd, false, []( const S& ) { return V{ Type::real( SI::h_bar ) }; } }, // [J s]
        { "m_e",               fd, false, []( const S& ) { return V{ Type::real( SI::m_e ) }; } },   // [kg]
        { "e_e",               fd, false, []( const S& ) { return V{ Type::real( SI::e_e ) }; } },   // [C]
    };
    return table;
}

const BuiltinScalar* findBuiltinScalar( const std::string& name ) {
    // scalarValue() runs per plan sync, so the lookup is hashed rather than a
    // linear string scan.
    static const std::unordered_map<std::string, const BuiltinScalar*> index = [] {
        std::unordered_map<std::string, const BuiltinScalar*> m;
        for ( const BuiltinScalar& b : builtinScalars() ) m.emplace( b.name, &b );
        return m;
    }();
    const auto it = index.find( name );
    return it == index.end() ? nullptr : it->second;
}

} // namespace PHOENIX::System
