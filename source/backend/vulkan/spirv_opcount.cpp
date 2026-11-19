/**
 * @file spirv_opcount.cpp
 * @brief Walks a SPIR-V word stream to tally its instruction mix.
 */

#include "backend/vulkan/spirv_opcount.hpp"

namespace PHOENIX::VK {

namespace {

/**
 * @brief The SPIR-V opcodes the cost model counts.
 * Spelled out rather than taken from `spirv.hpp`, so the reader depends on no
 * particular Vulkan-Headers revision.
 */
enum : std::uint16_t {
    OpLoad = 61, ///< load through a pointer
    OpStore = 62, ///< store through a pointer
    OpCopyMemory = 63, ///< memory-to-memory copy
    OpAccessChain = 65, ///< pointer into a composite; address arithmetic only

    OpFNegate = 127, ///< float negate
    OpFAdd = 129, ///< float add
    OpFSub = 131, ///< float subtract
    OpFMul = 133, ///< float multiply
    OpFDiv = 136, ///< float divide
    OpFMod = 141, ///< float modulo, sign of the divisor
    OpFRem = 140, ///< float remainder, sign of the dividend

    OpVectorTimesScalar = 142, ///< vector scaled by a scalar
    OpDot = 148, ///< dot product

    OpExtInst = 12, ///< GLSL.std.450: sqrt/sin/cos/exp/log/...
};

}

KernelCostStore::Cost countSpirvOps( const std::uint32_t* words, std::size_t word_count ) {
    KernelCostStore::Cost cost;

    if ( !words || word_count < 5 || words[0] != 0x07230203u ) return cost;

    std::size_t i = 5;
    while ( i < word_count ) {
        const std::uint32_t first = words[i];
        const std::uint16_t opcode = std::uint16_t( first & 0xFFFFu );
        const std::uint16_t length = std::uint16_t( first >> 16 );

        if ( length == 0 || i + length > word_count ) break;

        switch ( opcode ) {
            case OpLoad:
                cost.loads++;
                break;
            case OpStore:
                cost.stores++;
                break;
            case OpCopyMemory:
                cost.loads++;
                cost.stores++;
                break;

            case OpFNegate:
            case OpFAdd:
            case OpFSub:
            case OpFMul:
            case OpFDiv:
            case OpFMod:
            case OpFRem:
            case OpVectorTimesScalar:
            case OpDot:
                cost.fp_ops++;
                break;

            case OpExtInst:
                cost.transcendentals++;
                break;

            default:
                break;
        }

        i += length;
    }

    return cost;
}

}
