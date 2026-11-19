/**
 * @file parse_boundary.cpp
 * @brief The `--boundary` clause parser.
 */

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

namespace {

/**
 * @brief Parses one boundary condition: `zero`, `periodic` or `absorber <coefficient>`.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] at [int&] Index of the condition keyword; advanced past the tokens consumed.
 * @return [PHOENIX::BoundarySpec] The parsed condition.
 * @throws std::runtime_error on an unknown keyword or an absorber coefficient outside [0, 1].
 */
PHOENIX::BoundarySpec parseBoundarySpec( int argc, char** argv, int& at ) {
    using namespace PHOENIX;
    BoundarySpec s;
    const std::string kind = std::string( argv[at] );
    if ( kind == "periodic" ) {
        s.kind = BoundaryKind::Periodic;
        ++at;
    } else if ( kind == "zero" ) {
        s.kind = BoundaryKind::Zero;
        ++at;
    } else if ( kind == "absorber" ) {
        s.kind = BoundaryKind::Absorber;
        ++at;
        if ( at >= argc || std::string( argv[at] )[0] == '-' ) {
            throw std::runtime_error( "--boundary absorber needs a coefficient in [0, 1] (e.g. `--boundary absorber 0.5 zero`)." );
        }
        char* endp = nullptr;
        const Type::real c = (Type::real)std::strtod( argv[at], &endp );
        if ( endp == argv[at] || *endp != '\0' || !std::isfinite( (double)c ) )
            throw std::runtime_error( "--boundary absorber coefficient '" + std::string( argv[at] ) + "' is not a number in [0, 1]." );
        if ( c < 0.0 || c > 1.0 )
            throw std::runtime_error( "--boundary absorber coefficient must be in [0, 1], got " + std::to_string( (double)c ) + "." );
        s.absorber = c;
        ++at;
    } else {
        throw std::runtime_error( "Unknown boundary condition '" + kind + "' (expected zero, periodic, or absorber <coefficient>)." );
    }
    return s;
}

}

void PHOENIX::SystemParameters::parseBoundaryClause( int argc, char** argv ) {
    p.boundary_x = BoundarySpec{};
    p.boundary_y = BoundarySpec{};
    int index = 0;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--boundary", argc, argv ) ) != -1 ) {
        std::vector<BoundarySpec> specs;
        ++index;
        while ( index < argc && specs.size() < 2 ) {
            if ( isBlockSeparator( argv[index] ) ) { ++index; continue; }
            if ( std::string( argv[index] )[0] == '-' ) break;
            specs.push_back( parseBoundarySpec( argc, argv, index ) );
        }
        if ( specs.empty() )
            throw std::runtime_error( "--boundary needs at least one condition (zero, periodic, or absorber <coefficient>)." );
        p.boundary_x = specs[0];
        p.boundary_y = specs.size() > 1 ? specs[1] : specs[0];
    }
    p.periodic_boundary_x = p.boundary_x.isPeriodic();
    p.periodic_boundary_y = p.boundary_y.isPeriodic();
}
