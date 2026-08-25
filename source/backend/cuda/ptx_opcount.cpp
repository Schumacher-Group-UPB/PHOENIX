#include "backend/cuda/ptx_opcount.hpp"

#include <cctype>

namespace PHOENIX {

namespace {

// True when `s` starts with `prefix` — PTX opcodes carry type suffixes
// (`ld.global.f32`, `fma.rn.f64`), so matching is by stem, not equality.
bool startsWith( const std::string& s, const char* prefix ) {
    std::size_t i = 0;
    for ( ; prefix[i]; ++i )
        if ( i >= s.size() || s[i] != prefix[i] ) return false;
    return true;
}

// Only floating-point arithmetic counts toward fp_ops; PTX spells the type in
// the suffix, so `add.s32` (an address computation) is excluded by this and
// `add.f32` is not.
bool isFloat( const std::string& op ) {
    return op.find( ".f32" ) != std::string::npos || op.find( ".f64" ) != std::string::npos ||
           op.find( ".f16" ) != std::string::npos;
}

} // namespace

KernelCostStore::Cost countPtxOps( const std::string& ptx ) {
    KernelCostStore::Cost cost;

    std::size_t pos = 0;
    while ( pos < ptx.size() ) {
        std::size_t eol = ptx.find( '\n', pos );
        if ( eol == std::string::npos ) eol = ptx.size();

        // First token of the line, skipping indentation and an optional
        // predicate guard ("@%p1 add.f32 ...").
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

            // Directives, labels and comments are not instructions.
            if ( op[0] != '.' && op[0] != '/' && op[0] != '{' && op[0] != '}' && op.back() != ':' ) {
                if ( startsWith( op, "ld." ) ) {
                    // Only global/generic traffic; ld.param and ld.shared do not
                    // touch DRAM and would drown out the real loads.
                    if ( op.find( ".param" ) == std::string::npos && op.find( ".shared" ) == std::string::npos )
                        cost.loads++;
                } else if ( startsWith( op, "st." ) ) {
                    if ( op.find( ".shared" ) == std::string::npos ) cost.stores++;
                } else if ( startsWith( op, "fma." ) || startsWith( op, "mad." ) ) {
                    // One instruction, two arithmetic operations.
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

} // namespace PHOENIX
