#pragma once

/**
 * @file half.hpp
 * @brief IEEE-754 binary16 (half) conversion, without CUDA.
 *
 * The device matrix demotes real buffers to fp16 when the run's precision
 * ceiling asks for it. Semantics match `__float2half_rn` / `__half2float`
 * exactly: round-to-nearest-even on the way down, exact on the way up, with
 * subnormals, infinities and NaN payload-bit preservation handled. A looser
 * conversion would let fp16 runs drift silently instead of failing loudly.
 *
 * `half_t` is a plain 16-bit storage type, NOT an arithmetic type: it names the
 * two bytes that land in a device buffer. All arithmetic happens in float/double
 * on the host and in the DSL kernel on the device.
 */

#include <cstdint>
#include <cstring>

namespace PHOENIX {

/** @brief Plain two-byte binary16 storage; carries no arithmetic. */
struct half_t {
    std::uint16_t bits = 0; ///< raw binary16 bit pattern.
};
static_assert( sizeof( half_t ) == 2, "half_t must be exactly two bytes" );

namespace detail {

/** @brief Reinterpret the bit pattern of a float as uint32. */
inline std::uint32_t floatToBits( float f ) {
    std::uint32_t u;
    std::memcpy( &u, &f, sizeof( u ) );
    return u;
}

/** @brief Reinterpret a uint32 bit pattern as a float. */
inline float bitsToFloat( std::uint32_t u ) {
    float f;
    std::memcpy( &f, &u, sizeof( f ) );
    return f;
}

} // namespace detail

/** @brief Convert float to binary16, round-to-nearest-even. */
inline half_t halfFromFloat( float value ) {
    const std::uint32_t u = detail::floatToBits( value );
    const std::uint32_t sign = ( u >> 16 ) & 0x8000u;
    const std::int32_t exponent = std::int32_t( ( u >> 23 ) & 0xFFu ) - 127 + 15;
    const std::uint32_t mantissa = u & 0x007FFFFFu;

    half_t out;

    // Inf / NaN: keep NaN a NaN (a zero mantissa here would turn it into Inf).
    if ( ( ( u >> 23 ) & 0xFFu ) == 0xFFu ) {
        out.bits = std::uint16_t( sign | 0x7C00u | ( mantissa ? 0x0200u | std::uint16_t( mantissa >> 13 ) : 0u ) );
        return out;
    }

    if ( exponent >= 0x1F ) { // overflows the half exponent range
        out.bits = std::uint16_t( sign | 0x7C00u );
        return out;
    }

    if ( exponent <= 0 ) {
        // Subnormal half, or underflow to zero. Re-introduce the implicit 1 and
        // shift it down into the subnormal range, rounding to nearest even.
        if ( exponent < -10 ) {
            out.bits = std::uint16_t( sign );
            return out;
        }
        const std::uint32_t with_implicit = mantissa | 0x00800000u;
        const int shift = 14 - exponent;
        const std::uint32_t result = with_implicit >> shift;
        const std::uint32_t remainder_mask = ( 1u << shift ) - 1u;
        const std::uint32_t remainder = with_implicit & remainder_mask;
        const std::uint32_t halfway = 1u << ( shift - 1 );
        std::uint32_t rounded = result;
        if ( remainder > halfway || ( remainder == halfway && ( result & 1u ) ) ) rounded++;
        out.bits = std::uint16_t( sign | rounded );
        return out;
    }

    // Normal half.
    std::uint32_t result = ( std::uint32_t( exponent ) << 10 ) | ( mantissa >> 13 );
    const std::uint32_t remainder = mantissa & 0x1FFFu;
    // 0x1000 is the halfway point of the 13 discarded bits; ties go to even.
    if ( remainder > 0x1000u || ( remainder == 0x1000u && ( result & 1u ) ) ) result++;
    out.bits = std::uint16_t( sign | result );
    return out;
}

/** @brief Convert binary16 to float. Always exact: every half is representable as a float. */
inline float halfToFloat( half_t value ) {
    const std::uint32_t bits = value.bits;
    const std::uint32_t sign = ( bits & 0x8000u ) << 16;
    const std::uint32_t exponent = ( bits >> 10 ) & 0x1Fu;
    const std::uint32_t mantissa = bits & 0x03FFu;

    if ( exponent == 0 ) {
        if ( mantissa == 0 ) return detail::bitsToFloat( sign ); // +/- 0
        // Subnormal: normalize by shifting the mantissa up until the leading
        // bit drops out, adjusting the exponent to match.
        std::uint32_t m = mantissa;
        std::int32_t e = -1;
        do {
            m <<= 1;
            e++;
        } while ( ( m & 0x0400u ) == 0 );
        m &= 0x03FFu;
        return detail::bitsToFloat( sign | ( std::uint32_t( 127 - 15 - e ) << 23 ) | ( m << 13 ) );
    }

    if ( exponent == 0x1F ) // Inf / NaN
        return detail::bitsToFloat( sign | 0x7F800000u | ( mantissa << 13 ) );

    return detail::bitsToFloat( sign | ( ( exponent - 15 + 127 ) << 23 ) | ( mantissa << 13 ) );
}

} // namespace PHOENIX
