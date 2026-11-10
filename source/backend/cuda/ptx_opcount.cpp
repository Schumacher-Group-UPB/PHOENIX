/**
 * @file ptx_opcount.cpp
 * @brief Counts the static instruction mix of a kernel from its PTX text.
 */

#include "backend/cuda/ptx_opcount.hpp"

#include <cctype>

namespace PHOENIX {

namespace {

/**
 * @brief Whether @p s starts with @p prefix.
 * @param[in] s [const std::string&] TODO
 * @param[in] prefix [const char*] TODO
 * @return [bool] TODO
 * @note PTX opcodes carry a type suffix (`ld.global.f32`, `fma.rn.f64`), so matching is by stem
 * rather than equality.
 */
bool startsWith( const std::string& s, const char* prefix ) {
    std::size_t i = 0;
    for ( ; prefix[i]; ++i )
        if ( i >= s.size() || s[i] != prefix[i] ) return false;
    return true;
}

/**
 * @brief Whether an opcode is floating-point arithmetic.
 * @param[in] op [const std::string&] TODO
 * @return [bool] TODO
 * @note The type is in the suffix, which keeps `add.s32` (an address computation) out of fp_ops
 * while `add.f32` stays in.
 */
bool isFloat( const std::string& op ) {
    return op.find( ".f32" ) != std::string::npos || op.find( ".f64" ) != std::string::npos ||
           op.find( ".f16" ) != std::string::npos;
}

}

KernelCostStore::Cost countPtxOps( const std::string& ptx ) {
    KernelCostStore::Cost cost;

    std::size_t pos = 0;
    while ( pos < ptx.size() ) {
        std::size_t eol = ptx.find( '\n', pos );
        if ( eol == std::string::npos ) eol = ptx.size();

        std::size_t i = pos;
        while ( i < eol && std::isspace( (unsigned char)ptx[i] ) ) ++i;
        if ( i < eol && ptx[i] == '@' ) {
            while ( i < eol && !std::isspace( (unsigned char)ptx[i] ) ) ++i;
            while ( i < eol && std::isspace( (unsigned char)ptx[i] ) ) ++i;
        }
        std::size_t j = i;
        while ( j < eol && !std::isspace( (unsigned char)ptx[j] ) && ptx[j] != ';' ) ++j;

        if ( j > i ) {
            const std::string op = ptx.substr( i, j - i );

            if ( op[0] != '.' && op[0] != '/' && op[0] != '{' && op[0] != '}' && op.back() != ':' ) {
                if ( startsWith( op, "ld." ) ) {
                    if ( op.find( ".param" ) == std::string::npos && op.find( ".shared" ) == std::string::npos )
                        cost.loads++;
                } else if ( startsWith( op, "st." ) ) {
                    if ( op.find( ".shared" ) == std::string::npos ) cost.stores++;
                } else if ( startsWith( op, "fma." ) || startsWith( op, "mad." ) ) {
                    if ( isFloat( op ) ) cost.fp_ops += 2;
                } else if ( startsWith( op, "add." ) || startsWith( op, "sub." ) || startsWith( op, "mul." ) ||
                            startsWith( op, "div." ) || startsWith( op, "neg." ) || startsWith( op, "abs." ) ||
                            startsWith( op, "min." ) || startsWith( op, "max." ) ) {
                    if ( isFloat( op ) ) cost.fp_ops++;
                } else if ( startsWith( op, "sqrt." ) || startsWith( op, "rsqrt." ) || startsWith( op, "rcp." ) ||
                            startsWith( op, "sin." ) || startsWith( op, "cos." ) || startsWith( op, "ex2." ) ||
                            startsWith( op, "lg2." ) || startsWith( op, "tanh." ) ) {
                    cost.transcendentals++;
                }
            }
        }

        pos = eol + 1;
    }

    return cost;
}

}
