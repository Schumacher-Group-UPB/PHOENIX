#pragma once

#include <map>
#include <iomanip>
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

// Where GUI exports go. All are subfolders of THIS RUN's outputPath, so a run's
// screenshots and CSVs stay with its data. The directory is created lazily on
// first use (FileHandler::exportDir), so a run that exports nothing leaves no
// empty folders behind.
enum class ExportKind { Screenshot, Plot, Csv };

class FileHandler {
   public:
    std::map<std::string, std::ofstream> files;
    // outputPath is where THIS RUN writes. workspacePath is the --path the user
    // chose and is what toRunstring() emits. They are identical for every
    // headless run; the GUI calls useRunSubdirectory() to point outputPath at
    // <workspace>/run_NNN/ so successive launches do not overwrite each other,
    // while layouts and configs stay at the workspace root.
    std::string outputPath, workspacePath, outputName, outputFiletype;
    int fileout_precision = -1; // -1 = full precision (default); otherwise sets significant digits for txt output

    FileHandler();
    FileHandler( int argc, char** argv );
    FileHandler( FileHandler& other ) = delete;
    ~FileHandler();

    struct Header {
        // Spatial Parameters
        Type::real L_x, L_y;
        Type::real dx, dy;
        // Time Parameter
        Type::real t;
        // Oscillator Parameters
        Type::real t0, freq, sigma;

        Header() : L_x( 0 ), L_y( 0 ), dx( 0 ), dy( 0 ), t( 0 ), t0( 0 ), freq( 0 ), sigma( 0 ) {
        }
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

        friend std::ostream& operator<<( std::ostream& os, const Header& header ) {
            os << "LX " << header.L_x << " LY " << header.L_y << " DX " << header.dx << " DY " << header.dy << " TIME " << header.t;
            if ( header.t0 != 0 and header.freq != 0 and header.sigma != 0 )
                os << " OSC T0 " << header.t0 << " FREQ " << header.freq << " SIGMA " << header.sigma;
            return os;
        }
    };

    template <typename T>
    struct QueueItem {
        Type::host_vector<T> matrix;
        Type::uint32 N_c, N_r;
        Type::uint32  start_c, end_c, start_r, end_r, increment;
        Header header;
        std::string fpath;
    };

    std::string toPath( const std::string& name, const std::string& filetype );

    // Directory the history-matrix output lands in (see filehandler.cpp).
    std::string historyOutputDir() const;

    // Directory a GUI export of the given kind lands in: <outputPath>/{screenshots,plots,csv}/.
    // Created lazily on first use so a run that exports nothing leaves no empty
    // folder behind. Returns the path WITHOUT a trailing separator; callers
    // append "/" + filename.
    std::string exportDir( ExportKind kind ) const;

    std::ofstream& getFile( const std::string& name, const std::string& filetype = "txt" );

    bool loadMatrixFromFile( const std::string& filepath, Type::complex* buffer ) const;
    bool loadMatrixFromFile( const std::string& filepath, Type::real* buffer ) const;

    // --- Asynchronous matrix reads (GUI history browsing) -----------------
    //
    // A SEPARATE small read pool rather than a reuse of workerThreads: the
    // write workers can be saturated flushing a large --outEvery burst, and a
    // UI read queued behind hundreds of megabytes of pending writes would be
    // worse than the synchronous load it replaced. Two read threads is enough
    // — disk and the text parser, not core count, are the bottleneck.
    //
    // The API is `const` with mutable members because the GUI reaches the
    // FileHandler through a `const FileHandler&` in places (HistoryIndex);
    // every member below is only ever touched under readMutex.
    struct LoadResult {
        bool                       ok = false;
        std::vector<Type::complex> data;
        std::size_t                bytes() const { return data.size() * sizeof( Type::complex ); }
    };

    // Kick off (or join) a load of `path`. Never blocks. The returned future
    // is shared, so several callers asking for the same path get the same work;
    // a cached result returns a ready future immediately.
    std::shared_future<std::shared_ptr<const LoadResult>>
        requestMatrixLoad( const std::string& path, std::size_t expected_elements ) const;

    // Speculative loads. Paths already cached or in flight are ignored.
    void prefetchMatrices( const std::vector<std::string>& paths, std::size_t expected_elements ) const;

    // Drop everything the cache holds (e.g. after the user deletes history
    // files) so a re-created file at the same path is never served stale.
    // In-flight reads complete but their results are not cached (see readEpoch).
    void clearMatrixCache() const;

    // Current cache footprint / configured budget, for a UI readout.
    std::size_t matrixCacheBytes() const;
    std::size_t matrixCacheLimit() const;
    void        setMatrixCacheLimit( std::size_t bytes ) const;

    // Read-pool thread count (default 2). Only matters before the pool is
    // spawned: the read threads start lazily on the first request, and once
    // started the count is fixed for the life of the FileHandler.
    std::size_t readThreadCount() const;
    void        setReadThreadCount( std::size_t n ) const;

    void outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name );
    void outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out );
    void outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out );
    void outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name );

    void outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name );
    void outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out );
    void outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out );
    void outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name );

    std::vector<std::vector<Type::real>> loadListFromFile( const std::string& path, const std::string& name );
    void outputListToFile( const std::string& path, std::vector<std::vector<Type::real>>& data, const std::string& name );

    void init( int argc, char** argv );

    // Redirect this run's output into <workspacePath>/run_NNN/, picking the
    // first free three-digit index, and create the directory. Opt-in: only the
    // GUI calls it (via SimulationSession::setOutputAutoSuffix), so --harness,
    // scripts and every existing headless invocation keep writing straight into
    // --path. Returns the new outputPath.
    std::string useRunSubdirectory();

    void processQueue();
    void waitForCompletion();
    // Queue matrix is same footprint as outputMatrixToFile, but with a queue
    void queueComplexMatrix( const Type::host_vector<Type::complex>& matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out );
    void queueRealMatrix( const Type::host_vector<Type::real>& matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out );
    
    private:
    std::queue<std::variant<QueueItem<Type::complex>, QueueItem<Type::real>>> matrixQueue;
    std::mutex queueMutex;
    std::condition_variable queueCondition;
    std::condition_variable completionCondition;
    std::vector<std::thread> workerThreads;
    bool stopWorker;
    bool outputLog;

    // --- Asynchronous matrix reads ----------------------------------------
    // All read-pool state below is mutable and guarded by readMutex (the const
    // API is what the worker and the GUI both call). `readCacheLimit` is
    // mutable too so the GUI can adjust the memory budget through a const ref.
    struct ReadJob {
        std::string path;
        std::size_t expected = 0; // Nc*Nr from the index header, so the loader never re-parses it
    };

    mutable std::mutex   readMutex;
    mutable std::condition_variable readCondition;
    mutable std::deque<ReadJob> readQueue; // paths pending (carry expected_elements)
    mutable std::map<std::string, std::shared_future<std::shared_ptr<const LoadResult>>> readInFlight;
    // Promises must outlive the job so ~FileHandler can fulfil every waiting
    // future (ok=false) without a read ever having run.
    mutable std::map<std::string, std::promise<std::shared_ptr<const LoadResult>>>       readPromises;
    mutable std::map<std::string, std::shared_ptr<const LoadResult>>                     readCache;
    mutable std::list<std::string>     readLru;      // most-recently-used first
    mutable std::size_t                readCacheBytes = 0;
    mutable std::uint64_t              readEpoch = 0; // bumped by clearMatrixCache
    // Default cache budget is 2 GB; the CLI (--filehandler lru) and the GUI
    // (Developer -> File I/O) can change it. Read pool defaults to 2 threads.
    mutable std::size_t                readCacheLimit = 2ull * 1024 * 1024 * 1024;
    mutable std::size_t                readPoolThreadCount = 2;
    mutable std::vector<std::thread>   readThreads;
    mutable bool                       stopReadWorker = false;

    void readWorkerLoop() const;
    void ensureReadThreads() const;
    void touchLruLocked( const std::string& path ) const;
    void evictLruLocked() const;
};

std::vector<char*> readConfigFromFile( int argc, char** argv );

} // namespace PHOENIX