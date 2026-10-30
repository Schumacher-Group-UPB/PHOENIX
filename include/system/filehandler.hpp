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

namespace PHOENIX {

/**
 * @brief Where GUI exports go. All are subfolders of THIS RUN's outputPath, so a run's
 * screenshots and CSVs stay with its data. The directory is created lazily on
 * first use (FileHandler::exportDir), so a run that exports nothing leaves no
 * empty folders behind.
 */
enum class ExportKind { Screenshot, Plot, Csv };

/**
 * @brief Owns this run's output files and the asynchronous read pool.
 *
 * Non-copyable. Matrix writes are queued to worker threads; reads for the GUI
 * history browser run on a separate small pool (see the read-pool section).
 */
class FileHandler {
   public:
    /**
     * @brief One output stream plus the lock that serialises writes to it.
     *
     * Two queued writes can carry the same name (a history frame and the final
     * dump, or a repeated `--output`); each write truncates the file, so they
     * must not interleave. The lock is per name, so writes to different files
     * still overlap across the workers.
     *
     * The entry is heap-allocated because std::mutex is immovable while the
     * map must keep handing out stable references (see outputFile()).
     */
    struct OutputFile {
        std::ofstream stream; ///< Open stream for the file.
        std::mutex    mutex;  ///< Serialises writes/close for this name.
    };

    /// Open output streams by name. Guarded by filesMutex.
    std::map<std::string, std::unique_ptr<OutputFile>> files;

    /**
     * @brief Output locations.
     *
     * outputPath is where THIS RUN writes. workspacePath is the --path the user
     * chose and is what toRunstring() emits. They are identical for every
     * headless run; the GUI calls useRunSubdirectory() to point outputPath at
     * <workspace>/run_NNN/ so successive launches do not overwrite each other,
     * while layouts and configs stay at the workspace root.
     */
    std::string outputPath, workspacePath, outputName, outputFiletype;
    bool outputFiletypeExplicit = false; ///< True when --outputFileType was given (then the run-mode default never applies).
    int fileout_precision = -1; ///< -1 = full precision (default); otherwise sets significant digits for txt output.
    mutable std::string matrices_batch_; ///< Resolved `matrices/<batch>/` name (empty = auto).

    /** @brief Default constructor. */
    FileHandler();
    /** @brief Command-line argument constructor. */
    FileHandler( int argc, char** argv );
    FileHandler( FileHandler& other ) = delete; ///< Non-copyable.
    ~FileHandler();                              ///< Flushes and joins the worker threads.

    /** @brief Per-file header written above a matrix dump. */
    struct Header {
        Type::real L_x, L_y; ///< System size.
        Type::real dx, dy;   ///< Grid spacing.
        Type::real t;        ///< Simulation time.
        Type::real t0, freq, sigma; ///< Oscillator parameters.

        /** @brief Default constructor: all fields zero. */
        Header() : L_x( 0 ), L_y( 0 ), dx( 0 ), dy( 0 ), t( 0 ), t0( 0 ), freq( 0 ), sigma( 0 ) {
        }
        /** @brief Constructor from geometry and time; oscillator fields zero. */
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
        /** @brief Constructor from geometry, time and oscillator parameters. */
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

        /** @brief Write the header in its on-disk text form. */
        friend std::ostream& operator<<( std::ostream& os, const Header& header ) {
            os << "LX " << header.L_x << " LY " << header.L_y << " DX " << header.dx << " DY " << header.dy << " TIME " << header.t;
            if ( header.t0 != 0 and header.freq != 0 and header.sigma != 0 )
                os << " OSC T0 " << header.t0 << " FREQ " << header.freq << " SIGMA " << header.sigma;
            return os;
        }
    };

    /** @brief One queued asynchronous matrix write. */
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

    /** @brief Resolve an output path for `name` + `filetype`. */
    std::string toPath( const std::string& name, const std::string& filetype );

    /** @brief Directory the history-matrix output lands in (see filehandler.cpp). */
    std::string historyOutputDir() const;

    /**
     * @brief The per-invocation measurement batch folder, e.g. "batch_000".
     *
     * Resolved lazily on first use by scanning `<outputPath>/matrices/` for the
     * next free index, so rerunning into an existing workspace never mixes two
     * geometries or cadences in one folder. `--output matrices batch <name>`
     * overrides it (`setMatricesBatch`).
     */
    std::string matricesBatch() const;
    /** @brief Force the batch folder name (validated to a single path component). */
    void setMatricesBatch( const std::string& name );
    /**
     * @brief Directory for matrix output: `<outputPath>matrices/<batch>/<sub>/`.
     * @param sub  "series" for `--output interval`, "history" for history frames.
     *             The directory is created on demand by the write path.
     */
    std::string matricesOutputDir( const std::string& sub = "history" ) const;

    /** @brief The same path RELATIVE to outputPath, for the file writer's prefix argument. */
    std::string matricesOutputPrefix( const std::string& sub = "history" ) const;

    /**
     * @brief Directory a GUI export of the given kind lands in: <outputPath>/{screenshots,plots,csv}/.
     * Created lazily on first use so a run that exports nothing leaves no empty
     * folder behind. Returns the path WITHOUT a trailing separator; callers
     * append "/" + filename.
     */
    std::string exportDir( ExportKind kind ) const;

    /** @brief Open (creating if needed) the output stream for `name` + `filetype`.
     *
     * Single-threaded callers (the `scalar` / `times` tables) use this; the
     * asynchronous matrix writers go through outputFile() so they can hold the
     * per-name lock across their own write. */
    std::ofstream& getFile( const std::string& name, const std::string& filetype = "txt" );

    /**
     * @brief Open (creating if needed) the entry for `name` + `filetype`.
     *
     * Safe to call from any thread: the map is mutex-guarded and the returned
     * reference stays valid (map nodes are stable). Callers that write must
     * hold `entry.mutex` for the whole write, because the write closes the
     * stream and a concurrent writer with the same name would see it closed.
     */
    OutputFile& outputFile( const std::string& name, const std::string& filetype = "txt" );

    /** @brief True when any matrix/table write failed (open, write or close). */
    bool hadWriteError() const {
        return writeFailed_.load( std::memory_order_relaxed );
    }

    /** @brief Copy of the first write failure's message, or an empty string. */
    std::string firstWriteError() const;

    /** @brief Load a complex matrix from `filepath` into `buffer`. */
    bool loadMatrixFromFile( const std::string& filepath, Type::complex* buffer ) const;
    /** @brief Load a real matrix from `filepath` into `buffer`. */
    bool loadMatrixFromFile( const std::string& filepath, Type::real* buffer ) const;

    /**
     * @brief Asynchronous matrix reads (GUI history browsing).
     *
     * A SEPARATE small read pool rather than a reuse of workerThreads: the
     * write workers can be saturated flushing a large output/`--output every` burst, and a
     * UI read queued behind hundreds of megabytes of pending writes would be
     * worse than the synchronous load it replaced. Two read threads is enough
     * — disk and the text parser, not core count, are the bottleneck.
     *
     * The API is `const` with mutable members because the GUI reaches the
     * FileHandler through a `const FileHandler&` in places (HistoryIndex);
     * every member below is only ever touched under readMutex.
     */
    struct LoadResult {
        bool                       ok = false; ///< True when the load succeeded.
        std::vector<Type::complex> data;       ///< Loaded complex values.
        /** @brief Size of the payload in bytes. */
        std::size_t                bytes() const { return data.size() * sizeof( Type::complex ); }
    };

    /**
     * @brief Kick off (or join) a load of `path`. Never blocks. The returned future
     * is shared, so several callers asking for the same path get the same work;
     * a cached result returns a ready future immediately.
     */
    std::shared_future<std::shared_ptr<const LoadResult>>
        requestMatrixLoad( const std::string& path, std::size_t expected_elements ) const;

    /** @brief Speculative loads. Paths already cached or in flight are ignored. */
    void prefetchMatrices( const std::vector<std::string>& paths, std::size_t expected_elements ) const;

    /**
     * @brief Drop everything the cache holds (e.g. after the user deletes history
     * files) so a re-created file at the same path is never served stale.
     * In-flight reads complete but their results are not cached (see readEpoch).
     */
    void clearMatrixCache() const;

    /** @brief Current cache footprint, for a UI readout. */
    std::size_t matrixCacheBytes() const;
    /** @brief Configured cache budget, for a UI readout. */
    std::size_t matrixCacheLimit() const;
    /** @brief Set the cache budget in bytes. */
    void        setMatrixCacheLimit( std::size_t bytes ) const;

    /**
     * @brief Read-pool thread count (default 2). Only matters before the pool is
     * spawned: the read threads start lazily on the first request, and once
     * started the count is fixed for the life of the FileHandler.
     */
    std::size_t readThreadCount() const;
    /** @brief Set the read-pool thread count. */
    void        setReadThreadCount( std::size_t n ) const;

    /** @brief Write a complex sub-region to an open stream. */
    void outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name, const std::string& format = std::string(), int precision = -1 );
    /** @brief Write a complex sub-region to a named file. */
    void outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /** @brief Write a full complex matrix to a named file. */
    void outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out );
    /** @brief Write a full complex matrix to an open stream. */
    void outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name );

    /** @brief Write a real sub-region to an open stream. */
    void outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name, const std::string& format = std::string(), int precision = -1 );
    /** @brief Write a real sub-region to a named file. */
    void outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /** @brief Write a full real matrix to a named file. */
    void outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out );
    /** @brief Write a full real matrix to an open stream. */
    void outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name );

    /** @brief Load a multi-column list of reals from `path`. */
    std::vector<std::vector<Type::real>> loadListFromFile( const std::string& path, const std::string& name );
    /** @brief Write a multi-column list of reals to `path`. */
    void outputListToFile( const std::string& path, std::vector<std::vector<Type::real>>& data, const std::string& name );

    /** @brief Initialize from argv. */
    void init( int argc, char** argv );

    /**
     * @brief Resolve the default file format for the resolved run mode when
     *        `--outputFileType` was not given (D-E1-4): a history or
     *        `--output every` run defaults to binary (`ash`), a plain one-shot
     *        run keeps `txt`. An explicit `--outputFileType` always wins.
     */
    void resolveDefaultFiletype( bool repeated_output );

    /**
     * @brief Redirect this run's output into <workspacePath>/run_NNN/, picking the
     * first free three-digit index, and create the directory. Opt-in: only the
     * GUI calls it (via SimulationSession::setOutputAutoSuffix), so --harness,
     * scripts and every existing headless invocation keep writing straight into
     * --path. Returns the new outputPath.
     */
    std::string useRunSubdirectory();

    /** @brief Drain the write queue. */
    void processQueue();
    /** @brief Block until the write queue is empty. */
    void waitForCompletion();
    /** @brief Queue a complex matrix write; same footprint as outputMatrixToFile. */
    void queueComplexMatrix( Type::host_vector<Type::complex> matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    /** @brief Queue a real matrix write; same footprint as outputMatrixToFile. */
    void queueRealMatrix( Type::host_vector<Type::real> matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format = std::string(), int precision = -1 );
    
    private:
    /**
     * @brief Queue depth bound in bytes. Producers block once this many bytes of
     * pending writes are outstanding (bounded backpressure, no unbounded growth);
     * a single item is never blocked by its own size.
     */
    static constexpr std::size_t kMaxPendingBytes = 1ull << 30; // 1 GiB

    /**
     * @brief Guards `files`. Every lookup/insertion goes through it, so the
     * write workers can add their own stream while another thread (including
     * the solver's main thread) opens `scalar` / `times`.
     */
    mutable std::mutex filesMutex;
    /** @brief First failed write, for the run-level error report. Guarded by failureMutex. */
    mutable std::mutex failureMutex;
    mutable std::string firstWriteError_;
    mutable std::set<std::string> reportedWriteFailures; ///< Log each failing file once.
    std::atomic<bool>  writeFailed_{ false }; ///< Set by recordFailure(); read lock-free.

    std::queue<std::variant<QueueItem<Type::complex>, QueueItem<Type::real>>> matrixQueue; ///< Pending writes.
    std::size_t pendingBytes = 0;             ///< Approximate bytes held by matrixQueue.
    /**
     * @brief Items popped by a worker but not yet written.
     *
     * waitForCompletion() must wait for these too: an empty queue only means
     * everything was handed to a worker, not that the files are on disk.
     */
    std::size_t inflight = 0;
    std::mutex queueMutex;                    ///< Guards matrixQueue/pendingBytes/inflight.
    std::condition_variable queueCondition;   ///< Signals new work to the writers.
    std::condition_variable queueSpaceCondition; ///< Signals drained space to blocked producers.
    std::condition_variable completionCondition; ///< Signals queue drain.
    std::vector<std::thread> workerThreads;   ///< Write workers.
    bool stopWorker;                          ///< Shutdown flag for the write workers.

    /**
     * @brief Asynchronous matrix reads.
     *
     * All read-pool state below is mutable and guarded by readMutex (the const
     * API is what the worker and the GUI both call). `readCacheLimit` is mutable
     * too so the GUI can adjust the memory budget through a const ref.
     */
    struct ReadJob {
        std::string path;        ///< File to load.
        std::size_t expected = 0; ///< Nc*Nr from the index header, so the loader never re-parses it.
    };

    mutable std::mutex   readMutex;               ///< Guards all read-pool state.
    mutable std::condition_variable readCondition; ///< Signals new read work.
    mutable std::deque<ReadJob> readQueue;        ///< Paths pending (carry expected_elements).
    mutable std::map<std::string, std::shared_future<std::shared_ptr<const LoadResult>>> readInFlight; ///< Loads in progress.
    /**
     * @brief Promises must outlive the job so ~FileHandler can fulfil every waiting
     * future (ok=false) without a read ever having run.
     */
    mutable std::map<std::string, std::promise<std::shared_ptr<const LoadResult>>>       readPromises;
    mutable std::map<std::string, std::shared_ptr<const LoadResult>>                     readCache; ///< Completed loads.
    mutable std::list<std::string>     readLru;      ///< most-recently-used first
    mutable std::size_t                readCacheBytes = 0; ///< Current cache footprint.
    mutable std::uint64_t              readEpoch = 0; ///< bumped by clearMatrixCache
    /**
     * @brief Default cache budget is 2 GB; the CLI (--filehandler lru) and the GUI
     * (Developer -> File I/O) can change it. Read pool defaults to 2 threads.
     */
    mutable std::size_t                readCacheLimit = 2ull * 1024 * 1024 * 1024;
    mutable std::size_t                readPoolThreadCount = 2; ///< Read-pool size.
    mutable std::vector<std::thread>   readThreads;             ///< Read workers.
    mutable bool                       stopReadWorker = false;  ///< Shutdown flag for the read workers.

    /** @brief Body of a read worker. */
    void readWorkerLoop() const;
    /**
     * @brief Map lookup/insert for `name`, creating an unopened entry if needed.
     * Holds filesMutex internally; takes no per-name lock and opens nothing.
     */
    OutputFile& entryFor( const std::string& name );
    /**
     * @brief Open (truncating) a closed entry. The caller must hold entry.mutex
     * so two writers with the same name cannot both decide to reopen it.
     */
    void openEntry( OutputFile& entry, const std::string& name, const std::string& filetype );
    /**
     * @brief Record a failed write: logs it once, remembers the first reason and
     * marks the run as failed so the process exits non-zero.
     */
    void recordFailure( const std::string& name, const std::string& reason );
    /** @brief Start the read pool on first use. */
    void ensureReadThreads() const;
    /** @brief Mark `path` most-recently-used (caller holds readMutex). */
    void touchLruLocked( const std::string& path ) const;
    /** @brief Evict least-recently-used entries until within budget (caller holds readMutex). */
    void evictLruLocked() const;
};

/** @brief Expand `--config <file>` arguments in argv into their file contents. */
std::vector<char*> readConfigFromFile( int argc, char** argv );

/**
 * @brief Expand `--config <file>` pairs in an owned token list.
 *
 * Same precedence as readConfigFromFile(): config tokens are inserted after
 * `args[0]` and before the explicit tokens, so a later (CLI) token wins. Used by
 * `--runs`/`--harness` spec lines, which never pass through process argv.
 *
 * @param args  tokens including the program name at index 0.
 * @return      the expanded list, also including the program name.
 */
std::vector<std::string> expandConfigTokens( std::vector<std::string> args );

} // namespace PHOENIX

