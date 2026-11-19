#pragma once

/**
 * @file phoenix_archive.hpp
 * @brief RAII wrapper over the miniz zip API used by the `.phoenix` container code.
 * The reader and writer in `phoenix_project.cpp` only ever see named members, never zip internals.
 */

#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include "miniz_zip.h"

namespace PHOENIX::detail {

/**
 * @brief Minimal RAII wrapper over the miniz zip API.
 * An instance is either a reader or a writer, chosen by `openRead()` or `openWrite()`.
 * Failures are reported through the `bool` result and described by `error()`.
 */
class PhoenixArchive {
   public:
    /**
     * @brief Constructs a closed archive.
     */
    PhoenixArchive() = default;

    /**
     * @brief Closes the archive when it is still open.
     */
    ~PhoenixArchive() { close(); }

    /**
     * @brief Copying is disabled; the archive owns the underlying zip handle.
     */
    PhoenixArchive( const PhoenixArchive& )            = delete;

    /**
     * @brief Copy assignment is disabled; the archive owns the underlying zip handle.
     * @return [PhoenixArchive&] Never returned.
     */
    PhoenixArchive& operator=( const PhoenixArchive& ) = delete;

    /**
     * @brief Opens an existing zip file for reading.
     * @param[in] path [const std::string&] Path of the `.phoenix` file.
     * @return [bool] True on success; false with `error()` set when the file is not a readable zip archive.
     */
    bool openRead( const std::string& path ) {
        std::memset( &zip_, 0, sizeof( zip_ ) );
        if ( !mz_zip_reader_init_file( &zip_, path.c_str(), 0 ) ) {
            error_ = "unable to open '" + path + "' as a .phoenix (zip) archive";
            return false;
        }
        mode_ = Mode::Read;
        open_ = true;
        return true;
    }

    /**
     * @brief Creates a zip file for writing, truncating an existing one.
     * @param[in] path [const std::string&] Path of the `.phoenix` file to create.
     * @return [bool] True on success; false with `error()` set when the file cannot be created.
     */
    bool openWrite( const std::string& path ) {
        std::memset( &zip_, 0, sizeof( zip_ ) );
        if ( !mz_zip_writer_init_file( &zip_, path.c_str(), 0 ) ) {
            error_ = "unable to create '" + path + "'";
            return false;
        }
        mode_ = Mode::Write;
        open_ = true;
        return true;
    }

    /**
     * @brief Adds one named member to the archive.
     * Every member is deflated: matrix payloads are the bulk of the archive and
     * the small text members cost nothing to compress.
     * @param[in] name [const std::string&] Member path inside the archive.
     * @param[in] data [const void*] Payload bytes.
     * @param[in] size [size_t] Payload size in bytes.
     * @return [bool] True on success; false with `error()` set when the archive is not open for writing or miniz fails.
     */
    bool writeMember( const std::string& name, const void* data, size_t size ) {
        if ( mode_ != Mode::Write || !open_ ) {
            error_ = "archive not open for writing";
            return false;
        }
        const int level = MZ_DEFAULT_LEVEL;
        if ( !mz_zip_writer_add_mem( &zip_, name.c_str(), data, size, level ) ) {
            error_ = "failed to write member '" + name + "'";
            return false;
        }
        return true;
    }

    /**
     * @brief Adds one named text member to the archive.
     * @param[in] name [const std::string&] Member path inside the archive.
     * @param[in] contents [const std::string&] Text payload.
     * @return [bool] The result of `writeMember()` for the payload bytes.
     */
    bool writeMemberString( const std::string& name, const std::string& contents ) {
        return writeMember( name, contents.data(), contents.size() );
    }

    /**
     * @brief Extracts one member into a byte vector.
     * @param[in] name [const std::string&] Member path inside the archive.
     * @param[in,out] out [std::vector<char>&] Receives the decompressed bytes; cleared for an empty member.
     * @return [bool] True on success; false with `error()` set when the archive is not open for reading, the member is missing or extraction fails.
     */
    bool readMember( const std::string& name, std::vector<char>& out ) const {
        if ( mode_ != Mode::Read || !open_ ) {
            error_ = "archive not open for reading";
            return false;
        }
        const int idx = mz_zip_reader_locate_file( &zip_, name.c_str(), nullptr, 0 );
        if ( idx < 0 ) {
            error_ = "member not found: '" + name + "'";
            return false;
        }
        size_t size = 0;
        void*  p    = mz_zip_reader_extract_to_heap( &zip_, static_cast<mz_uint>( idx ), &size, 0 );
        if ( !p ) {
            if ( size == 0 ) {
                out.clear();
                return true;
            }
            error_ = "failed to extract member '" + name + "'";
            return false;
        }
        out.assign( static_cast<const char*>( p ), static_cast<const char*>( p ) + size );
        mz_free( p );
        return true;
    }

    /**
     * @brief Extracts one member as text.
     * @param[in] name [const std::string&] Member path inside the archive.
     * @param[in,out] out [std::string&] Receives the decompressed bytes; untouched on failure.
     * @return [bool] The result of `readMember()`.
     */
    bool readMemberString( const std::string& name, std::string& out ) const {
        std::vector<char> bytes;
        if ( !readMember( name, bytes ) ) return false;
        out.assign( bytes.data(), bytes.size() );
        return true;
    }

    /**
     * @brief Tests whether a member exists.
     * @param[in] name [const std::string&] Member path inside the archive.
     * @return [bool] True when the archive is open for reading and contains @p name.
     */
    bool hasMember( const std::string& name ) const {
        if ( mode_ != Mode::Read || !open_ ) return false;
        return mz_zip_reader_locate_file( &zip_, name.c_str(), nullptr, 0 ) >= 0;
    }

    /**
     * @brief Lists every non-directory member.
     * @return [std::vector<std::string>] Member paths in archive order; empty when the archive is not open for reading.
     */
    std::vector<std::string> listMembers() const {
        std::vector<std::string> names;
        if ( mode_ != Mode::Read || !open_ ) return names;
        const mz_uint n = mz_zip_reader_get_num_files( &zip_ );
        for ( mz_uint i = 0; i < n; i++ ) {
            mz_zip_archive_file_stat st;
            if ( mz_zip_reader_file_stat( &zip_, i, &st ) && !st.m_is_directory ) names.emplace_back( st.m_filename );
        }
        return names;
    }

    /**
     * @brief Writes the central directory of a writer archive.
     * @return [bool] True on success; false with `error()` set when the archive is not open for writing or miniz fails.
     */
    bool finalize() {
        if ( mode_ != Mode::Write || !open_ ) {
            error_ = "archive not open for writing";
            return false;
        }
        if ( !mz_zip_writer_finalize_archive( &zip_ ) ) {
            error_ = "failed to finalize archive";
            return false;
        }
        return true;
    }

    /**
     * @brief Releases the zip handle; a no-op when the archive is not open.
     */
    void close() {
        if ( !open_ ) return;
        if ( mode_ == Mode::Write )
            mz_zip_writer_end( &zip_ );
        else if ( mode_ == Mode::Read )
            mz_zip_reader_end( &zip_ );
        open_ = false;
    }

    /**
     * @brief Returns the description of the most recent failure.
     * @return [const std::string&] The error text; empty when no call has failed.
     */
    const std::string& error() const { return error_; }

   private:
    /**
     * @brief Direction the archive was opened in.
     */
    enum class Mode { None, Read, Write };

    mutable mz_zip_archive zip_{}; ///< miniz handle; mutable because miniz read calls take a non-const pointer.
    Mode    mode_ = Mode::None; ///< Direction the archive was opened in.
    bool    open_ = false; ///< True between a successful open and close().
    mutable std::string error_; ///< Description of the most recent failure.
};

}
