/**
 * @file ptx_opcount.cpp
 * @brief Counts the static instruction mix of a kernel from its PTX text.
 */

#include "backend/cuda/ptx_opcount.hpp"

#include <cctype>
#include "misc/string_util.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Whether an opcode is floating-point arithmetic.
 * @param[in] op [const std::string&] PTX opcode with its dotted type suffixes.
 * @return [bool] true for floating-point arithmetic opcodes.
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
                if ( Str::startsWith( op, "ld." ) ) {
                    if ( op.find( ".param" ) == std::string::npos && op.find( ".shared" ) == std::string::npos )
                        cost.loads++;
                } else if ( Str::startsWith( op, "st." ) ) {
                    if ( op.find( ".shared" ) == std::string::npos ) cost.stores++;
                } else if ( Str::startsWith( op, "fma." ) || Str::startsWith( op, "mad." ) ) {
                    if ( isFloat( op ) ) cost.fp_ops += 2;
                } else if ( Str::startsWith( op, "add." ) || Str::startsWith( op, "sub." ) || Str::startsWith( op, "mul." ) ||
                            Str::startsWith( op, "div." ) || Str::startsWith( op, "neg." ) || Str::startsWith( op, "abs." ) ||
                            Str::startsWith( op, "min." ) || Str::startsWith( op, "max." ) ) {
                    if ( isFloat( op ) ) cost.fp_ops++;
                } else if ( Str::startsWith( op, "sqrt." ) || Str::startsWith( op, "rsqrt." ) || Str::startsWith( op, "rcp." ) ||
                            Str::startsWith( op, "sin." ) || Str::startsWith( op, "cos." ) || Str::startsWith( op, "ex2." ) ||
                            Str::startsWith( op, "lg2." ) || Str::startsWith( op, "tanh." ) ) {
                    cost.transcendentals++;
                }
            }
        }

        pos = eol + 1;
    }

    return cost;
}

}
