#include "backend/vulkan/spirv_opcount.hpp"

namespace PHOENIX::VK {

namespace {

// SPIR-V opcodes we care about. Spelled out rather than pulled from
// spirv.hpp so this file stays a plain word-stream reader with no dependency on
// which Vulkan-Headers revision is fetched.
enum : std::uint16_t {
    OpLoad = 61,
    OpStore = 62,
    OpCopyMemory = 63,
    OpAccessChain = 65,

    OpFNegate = 127,
    OpFAdd = 129,
    OpFSub = 131,
    OpFMul = 133,
    OpFDiv = 136,
    OpFMod = 141,
    OpFRem = 140,

    OpVectorTimesScalar = 142,
    OpDot = 148,

    OpExtInst = 12, // GLSL.std.450: sqrt/sin/cos/exp/log/...
};

} // namespace

KernelCostStore::Cost countSpirvOps( const std::uint32_t* words, std::size_t word_count ) {
    KernelCostStore::Cost cost;

    // Magic number + 5-word header. A module that fails this is not SPIR-V, and
    // returning zeros is right: the counts are diagnostics, and refusing to
    // report them is better than reporting garbage from a misread stream.
    if ( !words || word_count < 5 || words[0] != 0x07230203u ) return cost;

    std::size_t i = 5;
    while ( i < word_count ) {
        const std::uint32_t first = words[i];
        const std::uint16_t opcode = std::uint16_t( first & 0xFFFFu );
        const std::uint16_t length = std::uint16_t( first >> 16 );

        // A zero length would not advance and would spin forever on a truncated
        // or corrupt module.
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
                // Every GLSL.std.450 import here is a transcendental or a
                // similar library call; the cheap ones (min/max/abs) are also
                // counted, which overstates this bucket slightly.
                cost.transcendentals++;
                break;

            default:
                break;
        }

        i += length;
    }

    return cost;
}

} // namespace PHOENIX::VK
