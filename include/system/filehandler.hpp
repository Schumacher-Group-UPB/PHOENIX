#pragma once

/**
 * @file filehandler.hpp
 * @brief Matrix/file output and asynchronous matrix reads.
 */

#include <map>
#include <iomanip>
#include <atomic>
#include <set>
#include <filesystem>
#include <vector>
#include <string>
#include <queue>
#include <deque>
#include <list>
#include <future>
#include <memory>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <fstream>
#include <sstream>
#include <iostream>
#include <complex>
#include <variant>
#include "core/types.hpp"
#include "misc/patch_io.hpp"

namespace PHOENIX {

/**
 * @brief Where GUI exports go: a subfolder of this run's outputPath, created lazily on first
 * use so a run that exports nothing leaves no empty folders behind.
 */
enum class ExportKind { Screenshot, Plot, Csv };

/**
 * @brief Owns this run's output files and the asynchronous read pool.
 * @note Non-copyable. Matrix writes are queued to worker threads; GUI history reads run on a
 * separate small pool.
 */
class FileHandler {
   public:
    /**
     * @brief One output stream plus the lock that serialises writes to it.
     * @note The lock is per name, so writes to different files still overlap across the
     * workers. Heap-allocated because std::mutex is immovable while the map must keep
     * handing out stable references.
     */
    struct OutputFile {
        std::ofstream stream; ///< Open stream for the file.
        std::mutex    mutex;  ///< Serialises writes/close for this name.
    };

    std::map<std::string, std::unique_ptr<OutputFile>> files; ///< Open output streams by name. Guarded by filesMutex.

    std::string outputPath, workspacePath, outputName, outputFiletype; ///< Output locations. @note `workspacePath` is the `--path` the user chose and what toRunstring() emits; useRunSubdirectory() points `outputPath` at `<workspace>/run_NNN/` so successive GUI launches do not overwrite each other. Both are equal for a headless run.
    bool outputFiletypeExplicit = false; ///< True when `--process output type` was given (then the run-mode default never applies).
    int fileout_precision = -1; ///< -1 = full precision (default); otherwise sets significant digits for txt output.
    mutable std::string matrices_batch_; ///< Resolved `matrices/<batch>/` name (empty = auto).

    /**
     * @brief Sets the output policy defaults and starts the write workers.
     * The pool is capped at four threads: disk bandwidth, not core count, is the
     * bottleneck and more threads would only contend on one mutex.
     */
    FileHandler();
    /**
     * @brief Default-constructs and then applies the argv output settings.
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments scanned for the output options.
     */
    FileHandler( int argc, char** argv );
    /**
     * @brief Copy construction is deleted; a FileHandler owns worker threads and open streams.
     * @param[in,out] other [FileHandler&] Object that would be copied; copying is deleted.
     */
    FileHandler( FileHandler& other ) = delete; ///< Non-copyable.
    /**
     * @brief Fulfils every pending read, then joins the read and write workers.
     * The read pool is torn down before the write pool so no read outlives the
     * object. A promised job that never ran is fulfilled with `ok = false`, so a
     * waiting future can never hang.
     */
    ~FileHandler();                              ///< Flushes and joins the worker threads.

    /**
     * @brief Per-file header written above a matrix dump.
     */
    struct Header {
        Type::real L_x, L_y; ///< System size.
        Type::real dx, dy;   ///< Grid spacing.
        Type::real t;        ///< Simulation time.
        Type::real t0, freq, sigma; ///< Oscillator parameters.

        /**
         * @brief Default constructor: all fields zero.
         */
        Header() : L_x( 0 ), L_y( 0 ), dx( 0 ), dy( 0 ), t( 0 ), t0( 0 ), freq( 0 ), sigma( 0 ) {
        }
        /**
         * @brief Constructor from geometry and time; oscillator fields zero.
         * @param[in] L_x [Type::real] System size in x [mum].
         * @param[in] L_y [Type::real] System size in y [mum].
         * @param[in] dx [Type::real] Grid spacing in x [mum].
         * @param[in] dy [Type::real] Grid spacing in y [mum].
         * @param[in] t [Type::real] Simulation time [ps].
         */
        Header( Type::real L_x, Type::real L_y, Type::real dx, Type::real dy, Type::real t ) : Header() {
            this->L_x = L_x;
            this->L_y = L_y;
            this->dx = dx;
            this->dy = dy;
            this->t = t;
            this->t0 = 0;
            this->freq = 0;
            this->sigma = 0;
        }
        /**
         * @brief Constructor from geometry, time and oscillator parameters.
         * @param[in] L_x [Type::real] System size in x [mum].
         * @param[in] L_y [Type::real] System size in y [mum].
         * @param[in] dx [Type::real] Grid spacing in x [mum].
         * @param[in] dy [Type::real] Grid spacing in y [mum].
         * @param[in] t [Type::real] Simulation time [ps].
         * @param[in] t0 [Type::real] Oscillator centre time [ps].
         * @param[in] freq [Type::real] Oscillator frequency [1/ps].
         * @param[in] sigma [Type::real] Oscillator width [ps].
         */
        Header( Type::real L_x, Type::real L_y, Type::real dx, Type::real dy, Type::real t, Type::real t0, Type::real freq, Type::real sigma ) : Header() {
            this->L_x = L_x;
            this->L_y = L_y;
            this->dx = dx;
            this->dy = dy;
            this->t = t;
            this->t0 = t0;
            this->freq = freq;
            this->sigma = sigma;
        }

        /**
         * @brief Write the header in its on-disk text form.
         * @param[in,out] os [std::ostream&] Destination stream.
         * @param[in] header [const Header&] Header to write above the matrix data.
         * @return [std::ostream&] The stream @p os.
         */
        friend std::ostream& operator<<( std::ostream& os, const Header& header ) {
            os << "LX " << header.L_x << " LY " << header.L_y << " DX " << header.dx << " DY " << header.dy << " TIME " << header.t;
            if ( header.t0 != 0 and header.freq != 0 and header.sigma != 0 )
                os << " OSC T0 " << header.t0 << " FREQ " << header.freq << " SIGMA " << header.sigma;
            return os;
        }
    };

    /**
     * @brief One queued asynchronous matrix write.
     * @tparam T Element type of the queued matrix, Type::complex or Type::real.
     */
    template <typename T>
    struct QueueItem {
        Type::host_vector<T> matrix; ///< Source values.
        Type::uint32 N_c, N_r;       ///< Grid dimensions.
        Type::uint32  start_c, end_c, start_r, end_r, increment; ///< Region and subsampling.
        Header header;               ///< Header to write.
        std::string fpath;           ///< Destination path.
        std::string format;           ///< Per-output format (empty = global outputFiletype).
        int          precision = -1; ///< Per-output text precision (-1 = global).
    };

    /**
     * @brief One queued asynchronous patch-file write.
     */
    struct PatchQueueItem {
        Output::PatchSet set;  ///< Cores and metadata to write.
        std::string      name; ///< Output name without the `.patches` suffix and extension.
        std::string      format; ///< Per-output format (empty = global outputFiletype).
        int              precision = -1; ///< Per-output text precision (-1 = global).
    };

    /**
     * @brief Resolve an output path for `name` + `filetype`.
     * @param[in] name [const std::string&] Output name without extension.
     * @param[in] filetype [const std::string&] File extension without the dot, e.g. "txt", "npy" or "ash".
     * @return [std::string] Path of the form `<outputPath>[<name>_]<name>.<filetype>`.
     */
    std::string toPath( const std::string& name, const std::string& filetype );

    /**
     * @brief Directory the history-matrix output lands in (see filehandler.cpp).
     * @return [std::string] `<outputPath>matrices/<batch>` without a trailing separator.
     */
    std::string historyOutputDir() const;

    /**
     * @brief Resolves the batch folder once, for the first free `batch_NNN`.
     * A candidate is taken when its directory is missing, empty or unreadable, so a
     * rerun into an existing workspace never shares a folder with older frames.
     * @return [std::string] Batch folder name, e.g. `batch_000`.
     * @note Resolved lazily by scanning `<outputPath>/matrices/` for the next free index, so
     * a rerun into an existing workspace never mixes two geometries or cadences.
     */
    std::string matricesBatch() const;
    /**
     * @brief Force the batch folder name (validated to a single path component).
     * @param[in] name [const std::string&] Batch folder name; a single path component.
     * @throws std::runtime_error when @p name is empty, `.`, `..` or contains a path separator.
     */
    void setMatricesBatch( const std::string& name );
    /**
     * @brief Absolute matrix output directory for @p sub.
     * @param[in] sub [const std::string&] "series" for `--output interval`, "history" for history frames; created on
     * demand by the write path.
     * @return [std::string] Absolute directory path.
     */
    std::string matricesOutputDir( const std::string& sub = "history" ) const;

    /**
     * @brief The same path RELATIVE to outputPath, for the file writer's prefix argument.
     * History frames sit directly in the batch folder so a reader only looks one
     * level down; the periodic full-matrix series gets its own `series/` child.
     * @param[in] sub [const std::string&] "series" or "history", as for matricesOutputDir().
     * @return [std::string] Path relative to outputPath.
     */
    std::string matricesOutputPrefix( const std::string& sub = "history" ) const;

    /**
     * @brief Directory a GUI export of the given kind lands in:
     * `<outputPath>/{screenshots,plots,csv}/`.
     * `create_directories` with an error_code is idempotent and non-throwing, so no
     * folder exists until an export asks for it.
     * @param[in] kind [ExportKind] Export category selecting the sub-folder.
     * @return [std::string] The path without a trailing separator; callers append "/" + filename.
     */
    std::string exportDir( ExportKind kind ) const;

    /**
     * @brief Open (creating if needed) the output stream for @p name and @p filetype.
     * @param[in] name [const std::string&] Output name without extension.
     * @param[in] filetype [const std::string&] File extension without the dot, e.g. "txt", "npy" or "ash".
     * @return [std::ofstream&] Stream for the file; stays valid for the life of the FileHandler.
     * @note For single-threaded callers; the asynchronous matrix writers go through
     * outputFile() instead so they can hold the per-name lock across their own write.
     */
    std::ofstream& getFile( const std::string& name, const std::string& filetype = "txt" );

    /**
     * @brief Open (creating if needed) the entry for @p name and @p filetype.
     * @param[in] name [const std::string&] Output name without extension.
     * @param[in] filetype [const std::string&] File extension without the dot, e.g. "txt", "npy" or "ash".
     * @return [OutputFile&] Entry holding the stream and its mutex.
     * @note Safe from any thread; the returned reference stays valid. A caller that writes
     * must hold `entry.mutex` for the whole write, because the write closes the stream.
     */
    OutputFile& outputFile( const std::string& name, const std::string& filetype = "txt" );

    /**
     * @brief True when any matrix/table write failed (open, write or close).
     * @return [bool] true when a write failed.
     */
    bool hadWriteError() const {
        return writeFailed_.load( std::memory_order_relaxed );
    }

    /**
     * @brief Copy of the first write failure's message, or an empty string.
     * @return [std::string] `<name>: <reason>` of the first failure, or empty.
     */
    std::string firstWriteError() const;

    /**
     * @brief Reads a matrix file into @p buffer as complex values.
     * @param[in] filepath [const std::string&] Path of the matrix file to read.
     * @param[in,out] buffer [Type::complex*] Receives N_c * N_r values; the caller sizes it to the expected grid.
     * @return [bool] false, after a warning, when the file cannot be read.
     */
    bool loadMatrixFromFile( const std::string& filepath, Type::complex* buffer ) const;
    /**
     * @brief Reads a matrix file into @p buffer as real values.
     * @param[in] filepath [const std::string&] Path of the matrix file to read.
     * @param[in,out] buffer [Type::real*] Receives N_c * N_r values; the caller sizes it to the expected grid.
     * @return [bool] false, after a warning, when the file cannot be read.
     */
    bool loadMatrixFromFile( const std::string& filepath, Type::real* buffer ) const;

    /**
     * @brief One completed matrix read: the payload and whether it succeeded.
     */
    struct LoadResult {
        bool                       ok = false; ///< True when the load succeeded.
        std::vector<Type::complex> data;       ///< Loaded complex values.
        /**
         * @brief Size of the payload in bytes.
         * @return [std::size_t] Payload size in bytes.
         */
        std::size_t                bytes() const { return data.size() * sizeof( Type::complex ); }
    };

    /**
     * @brief Kick off (or join) a load of @p path without blocking.
     * @param[in] path [const std::string&] File path.
     * @param[in] expected_elements [std::size_t] Number of matrix elements (N_c * N_r) the file must contain.
     * @return [std::shared_future<std::shared_ptr<const LoadResult>>] A shared future, so several callers asking for the same path share the work; a
     * cached result returns a ready future.
     * @note The reads run on a small pool of their own, not on the write workers: a UI read
     * queued behind a large pending write burst would be worse than a synchronous load. Every
     * read-pool member is mutable and guarded by readMutex, because callers reach the
     * FileHandler through a `const FileHandler&`.
     */
    std::shared_future<std::shared_ptr<const LoadResult>>
        requestMatrixLoad( const std::string& path, std::size_t expected_elements ) const;

    /**
     * @brief Queues a load for every path that is neither cached nor in flight.
     * @param[in] paths [const std::vector<std::string>&] Matrix file paths.
     * @param[in] expected_elements [std::size_t] Number of matrix elements (N_c * N_r) the file must contain.
     */
    void prefetchMatrices( const std::vector<std::string>& paths, std::size_t expected_elements ) const;

    /**
     * @brief Drop everything the cache holds, so a re-created file is never served stale.
     * The epoch bump makes a read that overlapped the clear a miss: it may have read
     * a deleted file. Its future is still fulfilled.
     * @note In-flight reads complete but their results are not cached.
     */
    void clearMatrixCache() const;

    /**
     * @brief Current cache footprint, for a UI readout.
     * @return [std::size_t] Bytes currently cached.
     */
    std::size_t matrixCacheBytes() const;
    /**
     * @brief Configured cache budget, for a UI readout.
     * @return [std::size_t] Budget in bytes.
     */
    std::size_t matrixCacheLimit() const;
    /**
     * @brief Sets the cache budget and evicts down to it immediately.
     * @param[in] bytes [std::size_t] Cache budget in bytes.
     */
    void        setMatrixCacheLimit( std::size_t bytes ) const;

    /**
     * @brief Read-pool thread count (default 2).
     * @return [std::size_t] Number of read-pool threads.
     * @note Only matters before the pool spawns; it starts lazily on the first request and
     * the count is then fixed for the FileHandler's life.
     */
    std::size_t readThreadCount() const;
    /**
     * @brief Sets the read-pool size, clamped to 1..32.
     * The clamp is race-free: the count is only read by ensureReadThreads() before
     * the pool is spawned.
     * @param[in] n [std::size_t] Requested thread count.
     */
    void        setReadThreadCount( std::size_t n ) const;

    /**
     * @brief Writes a complex sub-region to an already-open stream and closes it.
     * A binary container is copied straight from the buffer only when the region
     * spans whole rows at stride 1; otherwise the selected values are compacted
     * first. A negative @p precision falls back to fileout_precision.
     * @param[in] buffer [const Type::complex*] Row-major matrix of N_c * N_r values.
     * @param[in] col_start [Type::uint32] First column of the region (inclusive).
     * @param[in] col_stop [Type::uint32] End column of the region (exclusive).
     * @param[in] row_start [Type::uint32] First row of the region (inclusive).
     * @param[in] row_stop [Type::uint32] End row of the region (exclusive).
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] increment [Type::uint32] Subsampling stride within the region.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in,out] out [std::ofstream&] Open output stream; the call closes it.
     * @param[in] name [const std::string&] Name used in failure messages.
     * @param[in] format [const std::string&] Container format token ("txt", "npy" or "ash"); empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name, const std::string& format = std::string(), int precision = -1 );
    /**
     * @brief Writes a complex sub-region to a named file under its per-name lock.
     * The lock spans the write and the reopen: the write closes the stream, so a
     * second writer with the same name would otherwise be handed a closed stream.
     * @param[in] buffer [const Type::complex*] Row-major matrix of N_c * N_r values.
     * @param[in] col_start [Type::uint32] First column of the region (inclusive).
     * @param[in] col_stop [Type::uint32] End column of the region (exclusive).
     * @param[in] row_start [Type::uint32] First row of the region (inclusive).
     * @param[in] row_stop [Type::uint32] End row of the region (exclusive).
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] increment [Type::uint32] Subsampling stride within the region.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in] out [const std::string&] Output name without extension; resolved through toPath().
     * @param[in] format [const std::string&] Container format token ("txt", "npy" or "ash"); empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /**
     * @brief Write a full complex matrix to a named file.
     * @param[in] buffer [const Type::complex*] Row-major matrix of N_c * N_r values.
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in] out [const std::string&] Output name without extension; resolved through toPath().
     */
    void outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out );
    /**
     * @brief Write a full complex matrix to an open stream.
     * @param[in] buffer [const Type::complex*] Row-major matrix of N_c * N_r values.
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in,out] out [std::ofstream&] Open output stream; the call closes it.
     * @param[in] name [const std::string&] Name used in failure messages.
     */
    void outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name );

    /**
     * @brief Writes a real sub-region to an already-open stream and closes it.
     * A binary container is copied straight from the buffer only when the region
     * spans whole rows at stride 1; otherwise the selected values are compacted
     * first. A negative @p precision falls back to fileout_precision.
     * @param[in] buffer [const Type::real*] Row-major matrix of N_c * N_r values.
     * @param[in] col_start [Type::uint32] First column of the region (inclusive).
     * @param[in] col_stop [Type::uint32] End column of the region (exclusive).
     * @param[in] row_start [Type::uint32] First row of the region (inclusive).
     * @param[in] row_stop [Type::uint32] End row of the region (exclusive).
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] increment [Type::uint32] Subsampling stride within the region.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in,out] out [std::ofstream&] Open output stream; the call closes it.
     * @param[in] name [const std::string&] Name used in failure messages.
     * @param[in] format [const std::string&] Container format token ("txt", "npy" or "ash"); empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name, const std::string& format = std::string(), int precision = -1 );
    /**
     * @brief Writes a real sub-region to a named file under its per-name lock.
     * The lock spans the write and the reopen: the write closes the stream, so a
     * second writer with the same name would otherwise be handed a closed stream.
     * @param[in] buffer [const Type::real*] Row-major matrix of N_c * N_r values.
     * @param[in] col_start [Type::uint32] First column of the region (inclusive).
     * @param[in] col_stop [Type::uint32] End column of the region (exclusive).
     * @param[in] row_start [Type::uint32] First row of the region (inclusive).
     * @param[in] row_stop [Type::uint32] End row of the region (exclusive).
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] increment [Type::uint32] Subsampling stride within the region.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in] out [const std::string&] Output name without extension; resolved through toPath().
     * @param[in] format [const std::string&] Container format token ("txt", "npy" or "ash"); empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /**
     * @brief Write a full real matrix to a named file.
     * @param[in] buffer [const Type::real*] Row-major matrix of N_c * N_r values.
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in] out [const std::string&] Output name without extension; resolved through toPath().
     */
    void outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out );
    /**
     * @brief Write a full real matrix to an open stream.
     * @param[in] buffer [const Type::real*] Row-major matrix of N_c * N_r values.
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in,out] out [std::ofstream&] Open output stream; the call closes it.
     * @param[in] name [const std::string&] Name used in failure messages.
     */
    void outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name );

    /**
     * @brief Writes the refinement-zone patch cores of one matrix next to its matrix file.
     * @param[in] set [const Output::PatchSet&] Zone cores and metadata.
     * @param[in] name [const std::string&] Name of the matrix file without extension; the patch file is `<name>.patches.npz` for the binary formats (`npy`, `ash`) and `<name>.patches.txt` for `txt`.
     * @param[in] format [const std::string&] Matrix container format token; empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     * @note An empty set writes nothing. A binary set beyond the classic ZIP limits (4 GiB, 65535 members) writes no file and is reported as a failure, like matrix write failures.
     */
    void outputPatchesToFile( const Output::PatchSet& set, const std::string& name, const std::string& format = std::string(), int precision = -1 );

    /**
     * @brief Load a multi-column list of reals from `path`.
     * @param[in] path [const std::string&] Text file with whitespace-separated columns; lines starting with `#` are skipped.
     * @param[in] name [const std::string&] Purpose of the file, used in log messages.
     * @return [std::vector<std::vector<Type::real>>] Columns of values; empty when the file cannot be opened.
     */
    std::vector<std::vector<Type::real>> loadListFromFile( const std::string& path, const std::string& name );
    /**
     * @brief Writes the columns as rows, padding ragged columns with NaN.
     * Every line carries the same arity so a reader can treat the file as a matrix;
     * an unset fileout_precision falls back to 10 significant digits.
     * @param[in] path [const std::string&] Destination text file path.
     * @param[in,out] data [std::vector<std::vector<Type::real>>&] Columns to write; the first column sets the row count.
     * @param[in] name [const std::string&] Purpose of the file, used in log messages.
     */
    void outputListToFile( const std::string& path, std::vector<std::vector<Type::real>>& data, const std::string& name );

    /**
     * @brief Applies `--path`/`--workspace`, `--name` and the output format.
     * The workspace directory is created only when the path was given explicitly;
     * the default `data/` appears on the first write, so an early-exit run leaves no
     * empty folder behind. The output format is normalised to an on-disk
     * extension here.
     * @param[in] argc [int] Number of command-line arguments.
     * @param[in,out] argv [char**] Command-line arguments scanned for the output options.
     */
    void init( int argc, char** argv );

    /**
     * @brief Resolve the default file format for the resolved run mode when
     * `--output type` was not given: a history or `--output every` run defaults to binary
     * (`ash`), a plain one-shot run keeps `txt`. An explicit flag always wins.
     * @param[in] repeated_output [bool] True when the run writes matrices repeatedly (history or `--output every`).
     */
    void resolveDefaultFiletype( bool repeated_output );

    /**
     * @brief Redirect this run's output into `<workspacePath>/run_NNN/`, picking the first
     * free three-digit index, and create the directory.
     * The scan is bounded at 100000 only so a corrupted workspace cannot spin
     * forever; past 999 the index simply grows more digits, which still sorts.
     * @return [std::string] The new outputPath, or the workspace root when the folder cannot be made.
     * @note Opt-in: only the GUI calls it, so `--harness`, scripts and every existing
     * headless invocation keep writing straight into `--path`.
     */
    std::string useRunSubdirectory();

    /**
     * @brief Write-worker body: pops one queued item at a time and writes it.
     */
    void processQueue();
    /**
     * @brief Blocks until every queued and in-flight write has finished.
     * An empty queue is not enough: an item popped by a worker is still in flight.
     */
    void waitForCompletion();
    /**
     * @brief Queues a complex matrix write, blocking while the queue is full.
     * @param[in] matrix [Type::host_vector<Type::complex>] Matrix values, moved into the queue.
     * @param[in] col_start [Type::uint32] First column of the region (inclusive).
     * @param[in] col_stop [Type::uint32] End column of the region (exclusive).
     * @param[in] row_start [Type::uint32] First row of the region (inclusive).
     * @param[in] row_stop [Type::uint32] End row of the region (exclusive).
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] increment [Type::uint32] Subsampling stride within the region.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in] out [const std::string&] Output name without extension; resolved through toPath().
     * @param[in] format [const std::string&] Container format token ("txt", "npy" or "ash"); empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void queueComplexMatrix( Type::host_vector<Type::complex> matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /**
     * @brief Queues a real matrix write, blocking while the queue is full.
     * @param[in] matrix [Type::host_vector<Type::real>] Matrix values, moved into the queue.
     * @param[in] col_start [Type::uint32] First column of the region (inclusive).
     * @param[in] col_stop [Type::uint32] End column of the region (exclusive).
     * @param[in] row_start [Type::uint32] First row of the region (inclusive).
     * @param[in] row_stop [Type::uint32] End row of the region (exclusive).
     * @param[in] N_c [const Type::uint32] Number of columns of the full matrix, which is the row stride of the buffer.
     * @param[in] N_r [const Type::uint32] Number of rows of the full matrix.
     * @param[in] increment [Type::uint32] Subsampling stride within the region.
     * @param[in] header [const Header&] Header to write above the matrix data.
     * @param[in] out [const std::string&] Output name without extension; resolved through toPath().
     * @param[in] format [const std::string&] Container format token ("txt", "npy" or "ash"); empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void queueRealMatrix( Type::host_vector<Type::real> matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /**
     * @brief Queues a patch-file write, blocking while the queue is full.
     * @param[in] set [Output::PatchSet] Zone cores and metadata, moved into the queue.
     * @param[in] name [const std::string&] Name of the matrix file without extension (see outputPatchesToFile()).
     * @param[in] format [const std::string&] Matrix container format token; empty selects the global output filetype.
     * @param[in] precision [int] Significant digits for text output; negative selects the global precision.
     */
    void queuePatches( Output::PatchSet set, const std::string& name, const std::string& format = std::string(), int precision = -1 );
    
    private:
    static constexpr std::size_t kMaxPendingBytes = 1ull << 30; ///< Queue depth bound in bytes: producers block once this much pending write is outstanding, but one item is never blocked by its own size.

    mutable std::mutex filesMutex; ///< Guards `files`, so a write worker can add its own stream while another thread opens `scalar` or `times`.
    mutable std::mutex failureMutex; ///< First failed write, for the run-level error report. Guarded by failureMutex.
    mutable std::string firstWriteError_; ///< Most recent failure description, as `<name>: <reason>`; empty until a write fails.
    mutable std::set<std::string> reportedWriteFailures; ///< Log each failing file once.
    std::atomic<bool>  writeFailed_{ false }; ///< Set by recordFailure(); read lock-free.

    std::queue<std::variant<QueueItem<Type::complex>, QueueItem<Type::real>, PatchQueueItem>> matrixQueue; ///< Pending writes.
    std::size_t pendingBytes = 0;             ///< Approximate bytes held by matrixQueue.
    std::size_t inflight = 0; ///< Items popped by a worker but not yet written. @note waitForCompletion() must wait for these too: an empty queue only means everything was handed to a worker, not that the files are on disk.
    std::mutex queueMutex;                    ///< Guards matrixQueue/pendingBytes/inflight.
    std::condition_variable queueCondition;   ///< Signals new work to the writers.
    std::condition_variable queueSpaceCondition; ///< Signals drained space to blocked producers.
    std::condition_variable completionCondition; ///< Signals queue drain.
    std::vector<std::thread> workerThreads;   ///< Write workers.
    bool stopWorker;                          ///< Shutdown flag for the write workers.

    /**
     * @brief Asynchronous matrix reads.
     * @note All read-pool state is mutable and guarded by readMutex; `readCacheLimit` is
     * mutable too so the GUI can adjust the memory budget through a const ref.
     */
    struct ReadJob {
        std::string path;        ///< File to load.
        std::size_t expected = 0; ///< Nc*Nr from the index header, so the loader never re-parses it.
    };

    mutable std::mutex   readMutex;               ///< Guards all read-pool state.
    mutable std::condition_variable readCondition; ///< Signals new read work.
    mutable std::deque<ReadJob> readQueue;        ///< Paths pending (carry expected_elements).
    mutable std::map<std::string, std::shared_future<std::shared_ptr<const LoadResult>>> readInFlight; ///< Loads in progress.
    mutable std::map<std::string, std::promise<std::shared_ptr<const LoadResult>>>       readPromises; ///< Promises must outlive the job so ~FileHandler can fulfil every waiting future with a failure without a read ever having run.
    mutable std::map<std::string, std::shared_ptr<const LoadResult>>                     readCache; ///< Completed loads.
    mutable std::list<std::string>     readLru;      ///< most-recently-used first
    mutable std::size_t                readCacheBytes = 0; ///< Current cache footprint.
    mutable std::uint64_t              readEpoch = 0; ///< bumped by clearMatrixCache
    mutable std::size_t                readCacheLimit = 2ull * 1024 * 1024 * 1024; ///< Cache budget (default 2 GB) and read-pool size (default 2 threads); both are settable from the CLI and the GUI's file I/O panel.
    mutable std::size_t                readPoolThreadCount = 2; ///< Read-pool size.
    mutable std::vector<std::thread>   readThreads;             ///< Read workers.
    mutable bool                       stopReadWorker = false;  ///< Shutdown flag for the read workers.

    /**
     * @brief Body of a read worker.
     * The file is read without holding readMutex: loadMatrixFromFile touches no
     * member state, so workers and the GUI never contend on the lock for the disk
     * read itself.
     */
    void readWorkerLoop() const;
    /**
     * @brief Map lookup/insert for @p name, creating an unopened entry if needed.
     * One guarded lookup for the whole call: a second, unguarded one could hand back
     * a default-constructed stream on a lost insert, which showed up as 0-byte output
     * files. Map nodes are stable, so the reference survives later insertions.
     * @param[in] name [const std::string&] Output name without extension.
     * @return [OutputFile&] Entry for the name; stable for the life of the FileHandler.
     * @note Holds filesMutex internally; takes no per-name lock and opens nothing.
     */
    OutputFile& entryFor( const std::string& name );
    /**
     * @brief Opens (truncating) a closed entry, creating its parent directory.
     * @param[in,out] entry [OutputFile&] Entry to open; the caller holds its mutex.
     * @param[in] name [const std::string&] Output name without extension.
     * @param[in] filetype [const std::string&] File extension without the dot, e.g. "txt", "npy" or "ash".
     * @note The caller must hold entry.mutex, so two writers with the same name cannot both
     * decide to reopen it.
     * @note The caller holds `entry.mutex`, so two writers cannot both reopen it.
     */
    void openEntry( OutputFile& entry, const std::string& name, const std::string& filetype );
    /**
     * @brief Record a failed write: log it once, remember the first reason, and mark the run
     * as failed so the process exits non-zero.
     * A failed open is followed by the writer's own "is not open" check, so the log
     * line is emitted for the first failure of a file only.
     * @param[in] name [const std::string&] Output name the failure belongs to.
     * @param[in] reason [const std::string&] Failure description.
     */
    void recordFailure( const std::string& name, const std::string& reason );
    /**
     * @brief Starts the read pool on first use; the caller holds readMutex.
     */
    void ensureReadThreads() const;
    /**
     * @brief Marks @p path most-recently-used; the caller holds readMutex.
     * @param[in] path [const std::string&] Cached file path.
     */
    void touchLruLocked( const std::string& path ) const;
    /**
     * @brief Evict least-recently-used entries until within budget (caller holds readMutex).
     * An entry whose read is still in flight is never evicted: its result is about
     * to land in the cache. A stale LRU entry, left by clearMatrixCache(), is just
     * dropped.
     */
    void evictLruLocked() const;
};

/**
 * @brief Expand `--config <file>` arguments in argv into their file contents.
 * The tokens are held in a function-local static deque rather than a vector:
 * a deque keeps element addresses stable across push_back, and the caller keeps
 * the returned pointers.
 * @param[in] argc [int] Number of command-line arguments.
 * @param[in,out] argv [char**] Command-line arguments scanned for the output options.
 * @return [std::vector<char*>] Pointers into storage that stays alive across later calls.
 */
std::vector<char*> readConfigFromFile( int argc, char** argv );

/**
 * @brief Replaces every `--config <file>` pair with the tokens of that file.
 * The file tokens go immediately after argv[0] and before the explicit tokens,
 * so a last-match parser lets a CLI token beat a config file and a config file
 * beat a later-prepended import; the pairs themselves are dropped so no config
 * token can be read as a positional value. One `" "` token is emitted per config
 * line because the keyword-block parser relies on it. A missing or unreadable
 * file is warned about and skipped, and later files override earlier ones.
 * @param[in] args [std::vector<std::string>] Tokens including the program name at index 0.
 * @return [std::vector<std::string>] The expanded list, also including the program name.
 * @note Config tokens are inserted after `args[0]`, so a later CLI token wins. Used by
 * `--runs` and `--harness` spec lines, which never pass through process argv.
 */
std::vector<std::string> expandConfigTokens( std::vector<std::string> args );

}


