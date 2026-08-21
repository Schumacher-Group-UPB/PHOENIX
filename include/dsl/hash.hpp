#pragma once

// B234 subplan 17: tiny shared hashing helpers (include/dsl/hash.hpp).
//
// FNV-1a is deterministic, cheap and good enough for kernel-identity hashes
// (the JIT entry-name derivation and the disk-cache key). Single home so the
// solver (jit_runtime.cu) and the cache/compiler (jit_cache.cpp /
// jit_compiler.cpp) derive identical hashes instead of each carrying a copy.

#include <cstdint>
#include <cstdio>
#include <string>

namespace PHOENIX::DSL {

inline std::uint64_t fnv1a64( const std::string& s ) {
    std::uint64_t h = 14695981039346656037ull;
    for ( unsigned char c : s ) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

inline std::string hex64( std::uint64_t v ) {
    char buf[24];
    std::snprintf( buf, sizeof( buf ), "%016llx", static_cast<unsigned long long>( v ) );
    return buf;
}

} // namespace PHOENIX::DSL
