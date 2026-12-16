#pragma once

/**
 * @file hash.hpp
 * @brief FNV-1a hashing helpers for kernel-identity hashes and disk-cache keys.
 *
 * One home, so the solver, the compiler and the cache derive identical hashes.
 */

#include <cstdint>
#include <cstdio>
#include <string>

namespace PHOENIX::DSL {

/**
 * @brief FNV-1a 64-bit hash of a byte string.
 * @param[in] s [const std::string&] Bytes to hash.
 * @return [std::uint64_t] 64-bit hash with offset basis 14695981039346656037 and prime 1099511628211.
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
 * @param[in] v [std::uint64_t] Value to render.
 * @return [std::string] 16 hex digits, no `0x` prefix.
 */
inline std::string hex64( std::uint64_t v ) {
    char buf[24];
    std::snprintf( buf, sizeof( buf ), "%016llx", static_cast<unsigned long long>( v ) );
    return buf;
}

}
