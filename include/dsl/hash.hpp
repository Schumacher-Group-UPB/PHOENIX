#pragma once

/**
 * @file hash.hpp
 * @brief Tiny shared hashing helpers for kernel-identity hashes.
 *
 * FNV-1a is deterministic, cheap and good enough for the JIT entry-name
 * derivation and the disk-cache key. One home so the solver and the
 * cache/compiler derive identical hashes instead of each carrying a copy.
 */

#include <cstdint>
#include <cstdio>
#include <string>

namespace PHOENIX::DSL {

/**
 * @brief FNV-1a 64-bit hash of a byte string.
 * @param s  the text to hash.
 * @return the 64-bit FNV-1a digest.
 */
inline std::uint64_t fnv1a64( const std::string& s ) {
    std::uint64_t h = 14695981039346656037ull;
    for ( unsigned char c : s ) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

/**
 * @brief Lower-case zero-padded hexadecimal rendering of a 64-bit value.
 * @param v  the value to format.
 * @return 16 hex digits (no `0x` prefix).
 */
inline std::string hex64( std::uint64_t v ) {
    char buf[24];
    std::snprintf( buf, sizeof( buf ), "%016llx", static_cast<unsigned long long>( v ) );
    return buf;
}

} // namespace PHOENIX::DSL
