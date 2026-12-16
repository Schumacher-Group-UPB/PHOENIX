#pragma once
/**
 * @file patch_io.hpp
 * @brief Host-side serialisation of refinement-zone patch files (`<field>.patches.npz` and `<field>.patches.txt`).
 *
 * A patch set holds, for one state matrix at one time, the core cells of every zone of the refined levels.
 * The binary container is an NPZ archive (uncompressed ZIP of `.npy` members); the text container is a
 * sequence of PHOENIX text matrices, one per zone, whose header line carries the zone metadata.
 *
 * NPZ members:
 *  - `meta`: float64 array `[zones, 14]`, one row per zone, columns `level, zone, bx0, by0, bx1, by1, gx0, gy0, w, h, x_origin, y_origin, dx, dy`
 *    (see kPatchMetaColumns);
 *  - `t`: float64 array `[1, 1]`, the simulation time;
 *  - `level<l>_zone<k>`: the zone's core, shape `[h, w]` (row, column), in the run's complex element type.
 *
 * The NPZ container is also read back (parsePatchesNpz()); `.phoenix` projects and disk snapshots store it.
 *
 * Text: per zone `# SIZE <w> <h> LX .. LY .. DX .. DY .. TIME .. LEVEL .. ZONE .. BX0 .. BY0 .. BX1 .. BY1 .. GX0 .. GY0 .. XORIGIN .. YORIGIN .. :: PHOENIX_ MATRIX`
 * followed by the real block and the imaginary block of the core.
 */
#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/types.hpp"
#include "misc/matrix_io.hpp"
#include "misc/simple_binary.hpp"

namespace PHOENIX::Output {

/**
 * @brief Columns of the `meta` array of a patch NPZ, in order.
 */
inline constexpr const char* kPatchMetaColumns[] = { "level", "zone", "bx0", "by0", "bx1", "by1", "gx0", "gy0", "w", "h", "x_origin", "y_origin", "dx", "dy" };
inline constexpr std::size_t kPatchMetaWidth = 14; ///< Number of `meta` columns.

/**
 * @brief The core of one zone of a refined level.
 */
struct PatchBlock {
    int level = 0;                  ///< Refinement level `l`, resolution `x2^l`.
    int zone = 0;                   ///< Index of the zone in the hierarchy's zone list.
    long bx0 = 0, by0 = 0, bx1 = 0, by1 = 0; ///< Base-cell rectangle of the zone, end exclusive (may leave `[0, N]` on a periodic axis).
    long gx0 = 0, gy0 = 0;          ///< Level cell of the first core column and row (unwrapped, may be negative on a periodic axis).
    std::size_t w = 0, h = 0;       ///< Core size in level cells.
    double dx = 0, dy = 0;          ///< Level cell spacing [mum].
    double x_origin = 0, y_origin = 0; ///< Physical position of the first core cell [mum].
    std::vector<Type::complex> data; ///< `h * w` core values, row-major.
};

/**
 * @brief All patch cores of one state matrix at one time.
 */
struct PatchSet {
    double t = 0;                   ///< Simulation time [ps].
    std::vector<PatchBlock> blocks; ///< One block per zone, in zone-list order.

    /**
     * @brief Bytes of core data held, for queue accounting.
     * @return [std::size_t] Sum of the payload sizes.
     */
    std::size_t bytes() const {
        std::size_t n = 0;
        for ( const PatchBlock& b : blocks ) n += b.data.size() * sizeof( Type::complex );
        return n;
    }
};

namespace detail {

/**
 * @brief CRC-32 (IEEE 802.3, as ZIP stores it) of a byte range.
 * @param[in] data [const char*] First byte.
 * @param[in] size [std::size_t] Number of bytes.
 * @return [std::uint32_t] The checksum.
 */
inline std::uint32_t crc32( const char* data, std::size_t size ) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for ( std::uint32_t i = 0; i < 256; ++i ) {
            std::uint32_t c = i;
            for ( int k = 0; k < 8; ++k ) c = ( c & 1u ) ? 0xEDB88320u ^ ( c >> 1 ) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for ( std::size_t i = 0; i < size; ++i ) c = table[( c ^ static_cast<std::uint8_t>( data[i] ) ) & 0xFFu] ^ ( c >> 8 );
    return c ^ 0xFFFFFFFFu;
}

/**
 * @brief Appends a little-endian integer.
 * @param[in,out] out [std::vector<char>&] Destination.
 * @param[in] value [std::uint64_t] Value to append.
 * @param[in] bytes [int] Width in bytes (2 or 4).
 */
inline void appendLE( std::vector<char>& out, std::uint64_t value, int bytes ) {
    for ( int i = 0; i < bytes; ++i ) out.push_back( static_cast<char>( ( value >> ( 8 * i ) ) & 0xFFu ) );
}

/**
 * @brief Writes an uncompressed ZIP archive.
 * @param[in] members [const std::vector<std::pair<std::string, std::vector<char>>>&] Member name and content, in archive order.
 * @return [std::vector<char>] The archive bytes, or an empty vector when the members do not fit classic ZIP (more than 65535 members, a name longer than 65535 bytes,
 * or an archive of 4 GiB or more).
 */
inline std::vector<char> zipStore( const std::vector<std::pair<std::string, std::vector<char>>>& members ) {
    constexpr std::uint16_t kDosDate = 0x0021;
    constexpr std::uint64_t kLimit   = 0xFFFFFFFFu;
    std::uint64_t           total    = 22;
    for ( const auto& [name, content] : members ) {
        if ( name.size() > 0xFFFFu ) return {};
        total += 30 + 46 + 2 * static_cast<std::uint64_t>( name.size() ) + content.size();
    }
    if ( members.size() > 0xFFFFu || total >= kLimit ) return {};
    std::vector<char>        out;
    std::vector<char>        central;
    for ( const auto& [name, content] : members ) {
        const std::uint32_t crc    = crc32( content.data(), content.size() );
        const std::uint32_t offset = static_cast<std::uint32_t>( out.size() );
        const std::uint32_t size   = static_cast<std::uint32_t>( content.size() );
        const std::uint16_t nlen   = static_cast<std::uint16_t>( name.size() );
        appendLE( out, 0x04034b50u, 4 );
        appendLE( out, 20, 2 );
        appendLE( out, 0, 2 );
        appendLE( out, 0, 2 );
        appendLE( out, 0, 2 );
        appendLE( out, kDosDate, 2 );
        appendLE( out, crc, 4 );
        appendLE( out, size, 4 );
        appendLE( out, size, 4 );
        appendLE( out, nlen, 2 );
        appendLE( out, 0, 2 );
        out.insert( out.end(), name.begin(), name.end() );
        out.insert( out.end(), content.begin(), content.end() );

        appendLE( central, 0x02014b50u, 4 );
        appendLE( central, 20, 2 );
        appendLE( central, 20, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, kDosDate, 2 );
        appendLE( central, crc, 4 );
        appendLE( central, size, 4 );
        appendLE( central, size, 4 );
        appendLE( central, nlen, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, 0, 2 );
        appendLE( central, 0, 4 );
        appendLE( central, offset, 4 );
        central.insert( central.end(), name.begin(), name.end() );
    }
    const std::uint32_t central_offset = static_cast<std::uint32_t>( out.size() );
    out.insert( out.end(), central.begin(), central.end() );
    appendLE( out, 0x06054b50u, 4 );
    appendLE( out, 0, 2 );
    appendLE( out, 0, 2 );
    appendLE( out, members.size(), 2 );
    appendLE( out, members.size(), 2 );
    appendLE( out, central.size(), 4 );
    appendLE( out, central_offset, 4 );
    appendLE( out, 0, 2 );
    return out;
}

/**
 * @brief Reads a little-endian integer.
 * @param[in] bytes [const std::vector<char>&] Buffer.
 * @param[in] offset [std::size_t] Position of the first byte; the caller guarantees `offset + width <= bytes.size()`.
 * @param[in] width [int] Width in bytes (2 or 4).
 * @return [std::uint32_t] The value.
 */
inline std::uint32_t readLE( const std::vector<char>& bytes, std::size_t offset, int width ) {
    std::uint32_t value = 0;
    for ( int i = 0; i < width; ++i ) value |= std::uint32_t( static_cast<std::uint8_t>( bytes[offset + std::size_t( i )] ) ) << ( 8 * i );
    return value;
}

/**
 * @brief Reads the members of a stored (uncompressed) ZIP archive, as zipStore() writes it.
 * @param[in] archive [const std::vector<char>&] Archive bytes.
 * @param[out] members [std::vector<std::pair<std::string, std::vector<char>>>&] Member name and content, in archive order.
 * @return [bool] false when the archive is truncated, has no central directory, or holds a compressed member. The CRC is not verified.
 */
inline bool zipReadStored( const std::vector<char>& archive, std::vector<std::pair<std::string, std::vector<char>>>& members ) {
    members.clear();
    if ( archive.size() < 22 ) return false;
    std::size_t end = archive.size() - 22;
    while ( readLE( archive, end, 4 ) != 0x06054b50u ) {
        if ( end == 0 ) return false;
        --end;
    }
    const std::size_t count = readLE( archive, end + 10, 2 );
    std::size_t at = readLE( archive, end + 16, 4 );
    for ( std::size_t i = 0; i < count; ++i ) {
        if ( at + 46 > archive.size() || readLE( archive, at, 4 ) != 0x02014b50u ) return false;
        const std::uint32_t method = readLE( archive, at + 10, 2 ), size = readLE( archive, at + 20, 4 ), local = readLE( archive, at + 42, 4 );
        const std::size_t name_len = readLE( archive, at + 28, 2 ), extra_len = readLE( archive, at + 30, 2 ), comment_len = readLE( archive, at + 32, 2 );
        if ( method != 0 || at + 46 + name_len > archive.size() || std::size_t( local ) + 30 > archive.size() ) return false;
        const std::size_t data = std::size_t( local ) + 30 + readLE( archive, local + 26, 2 ) + readLE( archive, local + 28, 2 );
        if ( data + size > archive.size() ) return false;
        members.emplace_back( std::string( archive.begin() + std::ptrdiff_t( at + 46 ), archive.begin() + std::ptrdiff_t( at + 46 + name_len ) ),
                              std::vector<char>( archive.begin() + std::ptrdiff_t( data ), archive.begin() + std::ptrdiff_t( data + size ) ) );
        at += 46 + name_len + extra_len + comment_len;
    }
    return true;
}

}

/**
 * @brief Name of a zone's NPZ member (without `.npy`) and of its entry in a patch set.
 * @param[in] level [int] Refinement level.
 * @param[in] zone [int] Zone index.
 * @return [std::string] `level<l>_zone<k>`.
 */
inline std::string patchEntryName( int level, int zone ) {
    return "level" + std::to_string( level ) + "_zone" + std::to_string( zone );
}

/**
 * @brief Serialises a patch set as an NPZ archive.
 * @param[in] set [const PatchSet&] Patch cores and metadata.
 * @return [std::vector<char>] Archive bytes with members `meta`, `t` and one `level<l>_zone<k>` per block, in that order; empty when the set does not fit classic ZIP (see zipStore()).
 */
inline std::vector<char> serializePatchesNpz( const PatchSet& set ) {
    std::vector<std::pair<std::string, std::vector<char>>> members;
    std::vector<double> meta;
    meta.reserve( set.blocks.size() * kPatchMetaWidth );
    for ( const PatchBlock& b : set.blocks ) {
        const double row[kPatchMetaWidth] = { double( b.level ), double( b.zone ), double( b.bx0 ), double( b.by0 ), double( b.bx1 ), double( b.by1 ),
                                              double( b.gx0 ), double( b.gy0 ), double( b.w ), double( b.h ), b.x_origin, b.y_origin, b.dx, b.dy };
        meta.insert( meta.end(), row, row + kPatchMetaWidth );
    }
    members.emplace_back( "meta.npy", serialize_binary_ptr( meta.data(), set.blocks.size(), kPatchMetaWidth, "NUMPY" ) );
    members.emplace_back( "t.npy", serialize_binary_ptr( &set.t, 1, 1, "NUMPY" ) );
    for ( const PatchBlock& b : set.blocks )
        members.emplace_back( patchEntryName( b.level, b.zone ) + ".npy", serialize_binary_ptr( b.data.data(), b.h, b.w, "NUMPY" ) );
    return detail::zipStore( members );
}

/**
 * @brief Serialises a patch set as concatenated PHOENIX text matrices, one per zone.
 * @param[in] set [const PatchSet&] Patch cores and metadata.
 * @param[in] precision [int] Significant digits per value, or -1 for full round-trip precision.
 * @return [std::vector<char>] The text bytes. `LX`/`LY` are the extent `(w - 1) dx`, `(h - 1) dy` of the core cell centres, like every matrix header.
 */
inline std::vector<char> serializePatchesText( const PatchSet& set, int precision ) {
    std::vector<char> out;
    for ( const PatchBlock& b : set.blocks ) {
        std::ostringstream header;
        header << std::setprecision( std::numeric_limits<double>::max_digits10 )
               << "LX " << double( b.w - 1 ) * b.dx << " LY " << double( b.h - 1 ) * b.dy << " DX " << b.dx << " DY " << b.dy << " TIME " << set.t
               << " LEVEL " << b.level << " ZONE " << b.zone << " BX0 " << b.bx0 << " BY0 " << b.by0 << " BX1 " << b.bx1 << " BY1 " << b.by1
               << " GX0 " << b.gx0 << " GY0 " << b.gy0 << " XORIGIN " << b.x_origin << " YORIGIN " << b.y_origin;
        const std::vector<char> block = serializeTextMatrixComplex( b.h, b.w, precision, header.str(),
                                                                    [&]( std::size_t i, std::size_t j ) -> const Type::complex& { return b.data[i * b.w + j]; } );
        out.insert( out.end(), block.begin(), block.end() );
    }
    return out;
}

/**
 * @brief Reads a patch set from the bytes of a patch NPZ (the inverse of serializePatchesNpz()).
 * @param[in] bytes [const std::vector<char>&] Archive bytes with the members `meta`, `t` and one `level<l>_zone<k>` per `meta` row.
 * @param[out] set [PatchSet&] Receives the time and the blocks, in `meta` row order.
 * @param[out] error [std::string&] Receives a description when the call returns false.
 * @return [bool] false when the archive is malformed, a member is missing, or a core does not have the shape its `meta` row declares.
 */
inline bool parsePatchesNpz( const std::vector<char>& bytes, PatchSet& set, std::string& error ) {
    set = PatchSet{};
    std::vector<std::pair<std::string, std::vector<char>>> members;
    if ( !detail::zipReadStored( bytes, members ) ) {
        error = "not a patch archive (a stored ZIP of .npy members is expected)";
        return false;
    }
    const auto member = [&]( const std::string& name ) -> const std::vector<char>* {
        for ( const auto& [key, content] : members )
            if ( key == name + ".npy" ) return &content;
        return nullptr;
    };
    NumPyArray meta, time;
    const std::vector<char>* meta_bytes = member( "meta" );
    const std::vector<char>* time_bytes = member( "t" );
    if ( !meta_bytes || !time_bytes || !parse_numpy( *meta_bytes, meta, error ) || !parse_numpy( *time_bytes, time, error ) ) {
        if ( error.empty() ) error = "patch archive without `meta` or `t`";
        return false;
    }
    if ( time.real_data.size() != 1 || meta.cols() != kPatchMetaWidth || meta.real_data.size() != meta.rows() * kPatchMetaWidth ) {
        error = "malformed `meta` or `t` of the patch archive";
        return false;
    }
    set.t = time.real_data[0];
    for ( std::size_t row = 0; row < meta.rows(); ++row ) {
        const double* m = meta.real_data.data() + row * kPatchMetaWidth;
        PatchBlock b;
        b.level = int( m[0] );
        b.zone = int( m[1] );
        b.bx0 = long( m[2] );
        b.by0 = long( m[3] );
        b.bx1 = long( m[4] );
        b.by1 = long( m[5] );
        b.gx0 = long( m[6] );
        b.gy0 = long( m[7] );
        b.w = std::size_t( m[8] );
        b.h = std::size_t( m[9] );
        b.x_origin = m[10];
        b.y_origin = m[11];
        b.dx = m[12];
        b.dy = m[13];
        NumPyArray core;
        const std::vector<char>* core_bytes = member( patchEntryName( b.level, b.zone ) );
        if ( !core_bytes || !parse_numpy( *core_bytes, core, error ) ) {
            if ( error.empty() ) error = "patch archive without the core of " + patchEntryName( b.level, b.zone );
            return false;
        }
        if ( !core.complex || core.rows() != b.h || core.cols() != b.w || core.complex_data.size() != b.w * b.h ) {
            error = "core of " + patchEntryName( b.level, b.zone ) + " does not have the shape `meta` declares";
            return false;
        }
        b.data = std::move( core.complex_data );
        set.blocks.push_back( std::move( b ) );
    }
    return true;
}

}
