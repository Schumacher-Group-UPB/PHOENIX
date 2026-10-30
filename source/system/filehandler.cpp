#include "system/filehandler.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/matrix_io.hpp"
#include "misc/simple_binary.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>

PHOENIX::FileHandler::FileHandler() : outputPath( "data" ), workspacePath( "data/" ), outputName( "" ), stopWorker( false ) {
    // Disk bandwidth, not core count, is the bottleneck; a small pool avoids
    // dozens of threads contending on one mutex.
    const unsigned hw = std::thread::hardware_concurrency();
    const int      n  = (int)std::clamp<unsigned>( hw == 0 ? 1u : hw, 1u, 4u );
    workerThreads.reserve( (std::size_t)n );
    PHOENIX::print::debug( "Creating FileHandler with " + std::to_string( n ) + " worker threads..." );
    for ( int i = 0; i < n; i++ ) workerThreads.emplace_back( &PHOENIX::FileHandler::processQueue, this );
}

PHOENIX::FileHandler::FileHandler( int argc, char** argv ) : FileHandler() {
    init( argc, argv );
}

PHOENIX::FileHandler::~FileHandler() {
    // Tear down the read pool BEFORE the write pool so no read outlives the
    // object it was queued on. Every promise whose job never ran is fulfilled
    // with ok=false so a waiting future can never hang; in-flight reads (their
    // job already popped) finish, find their promise gone, and exit on the
    // stop flag.
    {
        std::lock_guard<std::mutex> lock( readMutex );
        stopReadWorker = true;
        for ( auto& [path, promise] : readPromises ) {
            (void)path;
            promise.set_value( std::make_shared<LoadResult>() ); // ok = false
        }
        readPromises.clear();
        readInFlight.clear();
        readQueue.clear();
        readCache.clear();
        readCacheBytes = 0;
        readLru.clear();
    }
    readCondition.notify_all();
    for ( auto& readThread : readThreads ) readThread.join();
    readThreads.clear();

    waitForCompletion();
    {
        std::lock_guard<std::mutex> lock( queueMutex );
        stopWorker = true;
    }
    queueCondition.notify_all();
    queueSpaceCondition.notify_all();
    for ( auto& workerThread : workerThreads ) workerThread.join();
}

void PHOENIX::FileHandler::init( int argc, char** argv ) {
    int index = 0;
    // --workspace is the GUI's spelling for this folder; --path/--outputPath
    // keep working unchanged -- every example, notebook and baseline uses
    // --path.
    bool path_explicit = false;
    if ( ( index = PHOENIX::CLIO::findInArgvLast( { "path", "workspace", "outputPath" }, argc, argv, "--" ) ) != -1 ) {
        outputPath    = PHOENIX::CLIO::getNextStringInput( argv, argc, "path", ++index );
        path_explicit = true;
    }
    if ( outputPath.empty() )
        outputPath = "data";
    if ( outputPath.back() != '/' )
        outputPath += "/";
    // The workspace is whatever --path resolved to. useRunSubdirectory() may
    // later move outputPath into a subfolder of it; workspacePath never moves.
    workspacePath = outputPath;

    if ( ( index = PHOENIX::CLIO::findInArgvLast( "--name", argc, argv ) ) != -1 )
        outputName = PHOENIX::CLIO::getNextStringInput( argv, argc, "name", ++index );

    // `--output type` is parsed earlier by SystemParameters and sets
    // outputFiletypeExplicit. The old --outputFileType spelling is a deprecated
    // alias and must not clobber the canonical value when both are present.
    if ( !outputFiletypeExplicit &&
         ( index = PHOENIX::CLIO::findInArgvLast( { "of", "outputFileType" }, argc, argv, "--" ) ) != -1 ) {
        outputFiletype = PHOENIX::CLIO::getNextStringInput( argv, argc, "outputFileType", ++index );
        PHOENIX::print::warn( "--outputFileType is deprecated; use `--output type <fmt>`." );
    }
    // Normalise the long spellings to the on-disk extension and reject anything
    // we do not write (MATLAB is intentionally not a supported container). An
    // explicit token pins the format for every write; otherwise the run-mode
    // default is resolved later by resolveDefaultFiletype().
    {
        PHOENIX::Output::MatrixFormat fmt;
        if ( !PHOENIX::Output::parseFormatToken( outputFiletype, fmt ) ) {
            if ( !outputFiletype.empty() )
                PHOENIX::print::warn( "Invalid output file type '" + outputFiletype + "'. Defaulting to 'txt'..." );
            outputFiletype = "txt";
        } else {
            outputFiletype = PHOENIX::Output::extensionFor( fmt );
            outputFiletypeExplicit = true;
        }
    }

    // Create the workspace only when the user asked for it explicitly. The
    // default "data" folder is created lazily by the first write (and by
    // run_manifest before writing manifest.json), so processes that never write
    // - a `--runs` batch parent, `--benchmark`, an early-exit directive - do
    // not leave an empty `data/` directory in the current working directory.
    if ( path_explicit ) {
        try {
            std::filesystem::create_directories( outputPath );
            PHOENIX::print::info( "Successfully created directory '" + outputPath + "'" );
        } catch ( std::filesystem::filesystem_error& e ) {
            PHOENIX::print::error( "Error creating directory '" + outputPath + "'", PHOENIX::print::Style::ColorText );
        }
    }

    if ( PHOENIX::CLIO::findInArgv( { "historyMatrix", "hm" }, argc, argv, 0, "--" ) != -1 ) {
        try {
            std::filesystem::create_directories( outputPath + "matrices" );
            PHOENIX::print::info( "Successfully created sub-directory '" + outputPath + "matrices'" );
        } catch ( std::filesystem::filesystem_error& e ) {
            PHOENIX::print::error( "Error creating directory '" + outputPath + "matrices'", PHOENIX::print::Style::ColorText );
        }
    }
}

void PHOENIX::FileHandler::resolveDefaultFiletype( bool repeated_output ) {
    if ( outputFiletypeExplicit ) {
        PHOENIX::print::info( "Output format: " + outputFiletype + " (--output type)" );
        return;
    }
    outputFiletype = repeated_output ? "ash" : "txt";
    PHOENIX::print::info( "Output format: " + outputFiletype
                          + ( repeated_output ? " (binary default for history / periodic-output runs)"
                                              : " (text default for one-shot dumps)" ) );
}

std::string PHOENIX::FileHandler::useRunSubdirectory() {
    // First free run_NNN. The scan is bounded only so a corrupted workspace
    // cannot spin forever; past 999 the index simply keeps counting with more
    // digits, which still sorts correctly for everything below it.
    for ( int i = 1; i < 100000; i++ ) {
        char idx[16];
        std::snprintf( idx, sizeof( idx ), "run_%03d/", i );
        const std::string candidate = workspacePath + idx;
        if ( std::filesystem::exists( candidate ) )
            continue;
        try {
            std::filesystem::create_directories( candidate );
        } catch ( const std::filesystem::filesystem_error& ) {
            // Leave outputPath at the workspace root rather than pointing it at
            // a directory that does not exist: a run that cannot make its own
            // folder should still be able to write.
            PHOENIX::print::warn( "Could not create run directory '" + candidate + "'; writing into '" + workspacePath + "'" );
            outputPath = workspacePath;
            return outputPath;
        }
        outputPath = candidate;
        PHOENIX::print::info( "Run output directory: '" + outputPath + "'" );
        return outputPath;
    }
    outputPath = workspacePath;
    return outputPath;
}

void PHOENIX::FileHandler::waitForCompletion() {
    std::unique_lock<std::mutex> lock( queueMutex );
    PHOENIX::print::info( "Waiting for FileHandler to finish, " + std::to_string( matrixQueue.size() ) + " items left in queue..." );
    // An empty queue only means every item was handed to a worker; files are
    // finished when nothing is in flight either.
    completionCondition.wait( lock, [this] { return matrixQueue.empty() && inflight == 0; } );
}

void PHOENIX::FileHandler::queueComplexMatrix( Type::host_vector<Type::complex> matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format, int precision ) {
    const std::size_t bytes = matrix.size() * sizeof( Type::complex );
    {
        std::unique_lock<std::mutex> lock( queueMutex );
        queueSpaceCondition.wait( lock, [this] { return stopWorker || matrixQueue.empty() || pendingBytes < kMaxPendingBytes; } );
        QueueItem<Type::complex> item( std::move( matrix ), N_c, N_r, col_start, col_stop, row_start, row_stop, increment, header, out );
        item.format = format;
        item.precision = precision;
        matrixQueue.emplace( std::move( item ) );
        pendingBytes += bytes;
    }
    queueCondition.notify_all();
}

void PHOENIX::FileHandler::queueRealMatrix( Type::host_vector<Type::real> matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format, int precision ) {
    const std::size_t bytes = matrix.size() * sizeof( Type::real );
    {
        std::unique_lock<std::mutex> lock( queueMutex );
        queueSpaceCondition.wait( lock, [this] { return stopWorker || matrixQueue.empty() || pendingBytes < kMaxPendingBytes; } );
        QueueItem<Type::real> item( std::move( matrix ), N_c, N_r, col_start, col_stop, row_start, row_stop, increment, header, out );
        item.format = format;
        item.precision = precision;
        matrixQueue.emplace( std::move( item ) );
        pendingBytes += bytes;
    }
    queueCondition.notify_all();
}

void PHOENIX::FileHandler::processQueue() {
    while ( true ) {
        PHOENIX::FileHandler::QueueItem<Type::complex> complexItem;
        PHOENIX::FileHandler::QueueItem<Type::real> realItem;
        bool          isComplex = false;
        std::size_t   itemBytes = 0;
        {
            std::unique_lock<std::mutex> lock( queueMutex );
            queueCondition.wait( lock, [this] { return !matrixQueue.empty() || stopWorker; } );

            if ( stopWorker && matrixQueue.empty() ) {
                completionCondition.notify_all();
                return;
            }

            if ( std::holds_alternative<PHOENIX::FileHandler::QueueItem<Type::complex>>( matrixQueue.front() ) ) {
                complexItem = std::move( std::get<PHOENIX::FileHandler::QueueItem<Type::complex>>( matrixQueue.front() ) );
                itemBytes   = complexItem.matrix.size() * sizeof( Type::complex );
                isComplex   = true;
            } else {
                realItem  = std::move( std::get<PHOENIX::FileHandler::QueueItem<Type::real>>( matrixQueue.front() ) );
                itemBytes = realItem.matrix.size() * sizeof( Type::real );
            }
            matrixQueue.pop();
            ++inflight;
        }

        if ( isComplex ) {
            outputMatrixToFile( complexItem.matrix.data(), complexItem.start_c, complexItem.end_c, complexItem.start_r, complexItem.end_r, complexItem.N_c, complexItem.N_r, complexItem.increment, complexItem.header, complexItem.fpath, complexItem.format, complexItem.precision );
        } else {
            outputMatrixToFile( realItem.matrix.data(), realItem.start_c, realItem.end_c, realItem.start_r, realItem.end_r, realItem.N_c, realItem.N_r, realItem.increment, realItem.header, realItem.fpath, realItem.format, realItem.precision );
        }

        {
            std::lock_guard<std::mutex> lock( queueMutex );
            pendingBytes -= itemBytes;
            --inflight;
            queueSpaceCondition.notify_all();
            if ( matrixQueue.empty() && inflight == 0 ) {
                completionCondition.notify_all();
            }
        }
    }
}

void PHOENIX::FileHandler::ensureReadThreads() const {
    // Lazy start: a headless run never browses history, so no read threads
    // exist until the first request. Guarded by readMutex (caller holds it).
    if ( !readThreads.empty() ) return;
    // Disk + text parser are the bottleneck, not cores; the pool defaults to 2
    // (see --filehandler threads / Developer -> File I/O).
    const std::size_t n = readPoolThreadCount;
    readThreads.reserve( n );
    for ( std::size_t i = 0; i < n; i++ )
        readThreads.emplace_back( &PHOENIX::FileHandler::readWorkerLoop, this );
}

std::shared_future<std::shared_ptr<const PHOENIX::FileHandler::LoadResult>>
PHOENIX::FileHandler::requestMatrixLoad( const std::string& path, std::size_t expected_elements ) const {
    std::shared_future<std::shared_ptr<const LoadResult>> future;
    {
        std::lock_guard<std::mutex> lock( readMutex );
        ensureReadThreads();

        // Cache hit: touch the LRU and hand back a ready future.
        const auto cacheIt = readCache.find( path );
        if ( cacheIt != readCache.end() ) {
            touchLruLocked( path );
            std::promise<std::shared_ptr<const LoadResult>> ready;
            future = ready.get_future().share();
            ready.set_value( cacheIt->second );
            return future;
        }

        // Already in flight: several prefetches of the same path share one read.
        const auto inFlightIt = readInFlight.find( path );
        if ( inFlightIt != readInFlight.end() )
            return inFlightIt->second;

        std::promise<std::shared_ptr<const LoadResult>> job;
        future = job.get_future().share();
        readInFlight.emplace( path, future );
        readPromises.emplace( path, std::move( job ) );
        readQueue.push_back( ReadJob{ path, expected_elements } );
    }
    readCondition.notify_all();
    return future;
}

void PHOENIX::FileHandler::prefetchMatrices( const std::vector<std::string>& paths, std::size_t expected_elements ) const {
    {
        std::lock_guard<std::mutex> lock( readMutex );
        ensureReadThreads();
        for ( const auto& p : paths ) {
            if ( readCache.find( p ) != readCache.end() ) continue;
            if ( readInFlight.find( p ) != readInFlight.end() ) continue;
            std::promise<std::shared_ptr<const LoadResult>> job;
            auto future = job.get_future().share();
            readInFlight.emplace( p, future );
            readPromises.emplace( p, std::move( job ) );
            readQueue.push_back( ReadJob{ p, expected_elements } );
        }
    }
    readCondition.notify_all();
}

void PHOENIX::FileHandler::clearMatrixCache() const {
    std::lock_guard<std::mutex> lock( readMutex );
    // Bump the epoch so reads that were already in flight when the cache was
    // cleared do NOT reinsert (they may have read a deleted file). Their
    // futures still get fulfilled; the caller just sees a cache miss next time.
    readEpoch++;
    readCache.clear();
    readCacheBytes = 0;
    readLru.clear();
}

std::size_t PHOENIX::FileHandler::matrixCacheBytes() const {
    std::lock_guard<std::mutex> lock( readMutex );
    return readCacheBytes;
}

std::size_t PHOENIX::FileHandler::matrixCacheLimit() const {
    std::lock_guard<std::mutex> lock( readMutex );
    return readCacheLimit;
}

void PHOENIX::FileHandler::setMatrixCacheLimit( std::size_t bytes ) const {
    std::lock_guard<std::mutex> lock( readMutex );
    readCacheLimit = bytes;
    evictLruLocked();
}

std::size_t PHOENIX::FileHandler::readThreadCount() const {
    std::lock_guard<std::mutex> lock( readMutex );
    return readPoolThreadCount;
}

void PHOENIX::FileHandler::setReadThreadCount( std::size_t n ) const {
    std::lock_guard<std::mutex> lock( readMutex );
    // A zero/insane pool is a footgun; clamp to something sane. Only read by
    // ensureReadThreads() before the pool is spawned, so this is race-free.
    readPoolThreadCount = std::clamp<std::size_t>( n, 1, 32 );
}

void PHOENIX::FileHandler::touchLruLocked( const std::string& path ) const {
    readLru.remove( path );
    readLru.push_front( path );
}

void PHOENIX::FileHandler::evictLruLocked() const {
    while ( readCacheBytes > readCacheLimit ) {
        if ( readLru.empty() ) break;
        const std::string victim = readLru.back();

        // Never evict an entry whose read is still in flight and unfulfilled:
        // its result is about to land in the cache. (readLru normally only
        // holds completed entries, so this is defensive.)
        const auto inFlightIt = readInFlight.find( victim );
        if ( inFlightIt != readInFlight.end() &&
             inFlightIt->second.valid() &&
             inFlightIt->second.wait_for( std::chrono::seconds( 0 ) ) != std::future_status::ready )
            break;

        const auto cacheIt = readCache.find( victim );
        if ( cacheIt == readCache.end() ) {
            readLru.pop_back(); // stale LRU entry (e.g. after clearMatrixCache)
            continue;
        }
        readCacheBytes -= cacheIt->second->bytes();
        readCache.erase( cacheIt );
        readLru.pop_back();
    }
}

void PHOENIX::FileHandler::readWorkerLoop() const {
    while ( true ) {
        ReadJob job;
        std::uint64_t epoch = 0;
        {
            std::unique_lock<std::mutex> lock( readMutex );
            readCondition.wait( lock, [this] { return !readQueue.empty() || stopReadWorker; } );
            if ( stopReadWorker && readQueue.empty() ) return;
            job = std::move( readQueue.front() );
            readQueue.pop_front();
            epoch = readEpoch;
        }

        // Read WITHOUT holding readMutex: loadMatrixFromFile does its own local
        // I/O and touches no member state (verified), so two workers + the GUI
        // never contend on the lock for the actual disk read + parse.
        auto result = std::make_shared<LoadResult>();
        result->data.resize( job.expected );
        result->ok = loadMatrixFromFile( job.path, result->data.data() );

        {
            std::lock_guard<std::mutex> lock( readMutex );
            // Insert only if the cache was not cleared while this read ran.
            if ( epoch == readEpoch && readCache.find( job.path ) == readCache.end() ) {
                readCache[job.path] = result;
                readCacheBytes += result->bytes();
                touchLruLocked( job.path );
                evictLruLocked();
            }
            const auto promiseIt = readPromises.find( job.path );
            if ( promiseIt != readPromises.end() ) {
                promiseIt->second.set_value( result );
                readPromises.erase( promiseIt );
            }
            readInFlight.erase( job.path );
        }
    }
}

bool PHOENIX::FileHandler::loadMatrixFromFile( const std::string& filepath, Type::complex* buffer ) const {
    Output::MatrixData matrix;
    std::string        error;
    if ( !Output::readMatrixFile( filepath, matrix, error ) ) {
#pragma omp critical
        PHOENIX::print::warn( "Unable to load '" + filepath + "': " + error, PHOENIX::print::Style::ColorText );
        return false;
    }
    const std::size_t n = matrix.elements();
    if ( matrix.complex ) {
        for ( std::size_t i = 0; i < n; ++i ) buffer[i] = matrix.cdata[i];
    } else {
        for ( std::size_t i = 0; i < n; ++i ) buffer[i] = Type::complex( matrix.rdata[i], Type::real( 0 ) );
    }
    PHOENIX::print::success( "Loaded " + std::to_string( n ) + " elements from '" + filepath + "'" );
    return true;
}

bool PHOENIX::FileHandler::loadMatrixFromFile( const std::string& filepath, Type::real* buffer ) const {
    Output::MatrixData matrix;
    std::string        error;
    if ( !Output::readMatrixFile( filepath, matrix, error ) ) {
#pragma omp critical
        PHOENIX::print::warn( "Unable to load '" + filepath + "': " + error, PHOENIX::print::Style::ColorText );
        return false;
    }
    const std::size_t n = matrix.elements();
    if ( matrix.complex ) {
        for ( std::size_t i = 0; i < n; ++i ) buffer[i] = Math::real( matrix.cdata[i] );
    } else {
        for ( std::size_t i = 0; i < n; ++i ) buffer[i] = matrix.rdata[i];
    }
    PHOENIX::print::success( "Loaded " + std::to_string( n ) + " elements from '" + filepath + "'" );
    return true;
}

void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name, const std::string& format, int precision ) {
    if ( !out.is_open() ) {
        recordFailure( name, "is not open" );
        return;
    }
    (void)N_r;

    increment = std::max<Type::uint32>( 1, increment );
    const std::size_t sub_cols = col_stop > col_start ? ( col_stop - col_start + increment - 1 ) / increment : 0;
    const std::size_t sub_rows = row_stop > row_start ? ( row_stop - row_start + increment - 1 ) / increment : 0;
    if ( sub_cols == 0 || sub_rows == 0 ) return;

    const std::string     fmt_name = format.empty() ? outputFiletype : format;
    const int             prec     = precision >= 0 ? precision : fileout_precision;
    Output::MatrixFormat  fmt      = Output::MatrixFormat::Txt;
    Output::parseFormatToken( fmt_name, fmt );
    std::ostringstream header_text;
    header_text << header;

    std::vector<char> bytes;
    if ( fmt == Output::MatrixFormat::Txt ) {
        bytes = Output::serializeTextMatrixComplex( sub_rows, sub_cols, prec, header_text.str(),
                                                    [&]( std::size_t i, std::size_t j ) -> const Type::complex& {
                                                        return buffer[(std::size_t)( row_start + i * increment ) * N_c + ( col_start + j * increment )];
                                                    } );
    } else if ( increment == 1 && N_c == sub_cols ) {
        bytes = Output::serialize_binary_ptr( buffer + (std::size_t)row_start * N_c + col_start, sub_rows, sub_cols,
                                              Output::magicFor( fmt ) );
    } else {
        std::vector<Type::complex> compact;
        compact.reserve( sub_rows * sub_cols );
        for ( Type::uint32 i = row_start; i < row_stop; i += increment )
            for ( Type::uint32 j = col_start; j < col_stop; j += increment )
                compact.push_back( buffer[(std::size_t)i * N_c + j] );
        bytes = Output::serialize_binary_ptr( compact.data(), sub_rows, sub_cols, Output::magicFor( fmt ) );
    }
    out.write( bytes.data(), (std::streamsize)bytes.size() );
    if ( !out ) {
        recordFailure( name, "write failed" );
        out.clear();
    }
    out.close();
    if ( out.fail() ) recordFailure( name, "close failed" );
}

void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format, int precision ) {
    // Hold the per-name lock across the whole write: this call closes the
    // stream, so a second writer with the same name must wait for it. The
    // reopen happens under the same lock, otherwise it would see the stream
    // open and hand the writer a closed stream moments later.
    const std::string fmt = format.empty() ? outputFiletype : format;
    auto&                       entry = entryFor( out );
    std::lock_guard<std::mutex> lock( entry.mutex );
    if ( !entry.stream.is_open() ) openEntry( entry, out, fmt );
    outputMatrixToFile( buffer, col_start, col_stop, row_start, row_stop, N_c, N_r, increment, header, entry.stream, out, fmt, precision );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out ) {
    auto&                       entry = entryFor( out );
    std::lock_guard<std::mutex> lock( entry.mutex );
    if ( !entry.stream.is_open() ) openEntry( entry, out, outputFiletype );
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, entry.stream, out );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name ) {
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, out, name );
}

void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name, const std::string& format, int precision ) {
    if ( !out.is_open() ) {
        recordFailure( name, "is not open" );
        return;
    }
    (void)N_r;

    increment = std::max<Type::uint32>( 1, increment );
    const std::size_t sub_cols = col_stop > col_start ? ( col_stop - col_start + increment - 1 ) / increment : 0;
    const std::size_t sub_rows = row_stop > row_start ? ( row_stop - row_start + increment - 1 ) / increment : 0;
    if ( sub_cols == 0 || sub_rows == 0 ) return;

    const std::string     fmt_name = format.empty() ? outputFiletype : format;
    const int             prec     = precision >= 0 ? precision : fileout_precision;
    Output::MatrixFormat  fmt      = Output::MatrixFormat::Txt;
    Output::parseFormatToken( fmt_name, fmt );
    std::ostringstream header_text;
    header_text << header;

    std::vector<char> bytes;
    if ( fmt == Output::MatrixFormat::Txt ) {
        bytes = Output::serializeTextMatrixReal( sub_rows, sub_cols, prec, header_text.str(),
                                                 [&]( std::size_t i, std::size_t j ) {
                                                     return buffer[(std::size_t)( row_start + i * increment ) * N_c + ( col_start + j * increment )];
                                                 } );
    } else if ( increment == 1 && N_c == sub_cols ) {
        bytes = Output::serialize_binary_ptr( buffer + (std::size_t)row_start * N_c + col_start, sub_rows, sub_cols,
                                              Output::magicFor( fmt ) );
    } else {
        std::vector<Type::real> compact;
        compact.reserve( sub_rows * sub_cols );
        for ( Type::uint32 i = row_start; i < row_stop; i += increment )
            for ( Type::uint32 j = col_start; j < col_stop; j += increment )
                compact.push_back( buffer[(std::size_t)i * N_c + j] );
        bytes = Output::serialize_binary_ptr( compact.data(), sub_rows, sub_cols, Output::magicFor( fmt ) );
    }
    out.write( bytes.data(), (std::streamsize)bytes.size() );
    if ( !out ) {
        recordFailure( name, "write failed" );
        out.clear();
    }
    out.close();
    if ( out.fail() ) recordFailure( name, "close failed" );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out, const std::string& format, int precision ) {
    const std::string fmt = format.empty() ? outputFiletype : format;
    auto&                       entry = entryFor( out );
    std::lock_guard<std::mutex> lock( entry.mutex );
    if ( !entry.stream.is_open() ) openEntry( entry, out, fmt );
    outputMatrixToFile( buffer, col_start, col_stop, row_start, row_stop, N_c, N_r, increment, header, entry.stream, out, fmt, precision );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out ) {
    auto&                       entry = entryFor( out );
    std::lock_guard<std::mutex> lock( entry.mutex );
    if ( !entry.stream.is_open() ) openEntry( entry, out, outputFiletype );
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, entry.stream, out );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name ) {
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, out, name );
}

std::vector<std::vector<PHOENIX::Type::real>> PHOENIX::FileHandler::loadListFromFile( const std::string& path, const std::string& name ) {
    std::vector<std::vector<Type::real>> data;
    std::ifstream filein;
    filein.open( path, std::ios::in );
    std::istringstream inputstring;
    std::string line;
    Type::real val;
    if ( not filein.is_open() ) {
        PHOENIX::print::warn( "Unable to load '" + path + "' for purpose '" + name + "'", PHOENIX::print::Style::ColorText );
        return data;
    }
    while ( getline( filein, line ) ) {
        if ( line.size() < 1 || line[0] == '#' )
            continue;
        inputstring = std::istringstream( line );
        Type::uint32 col = 0;
        while ( inputstring >> val ) {
            if ( data.size() <= col )
                data.push_back( std::vector<Type::real>() );
            data[col].push_back( val );
            col++;
        }
    }
    filein.close();
    PHOENIX::print::success( "Loaded " + std::to_string( data.size() ) + " columns from '" + path + "' for purpose: '" + name + "'" );
    return data;
}

void PHOENIX::FileHandler::outputListToFile( const std::string& path, std::vector<std::vector<Type::real>>& data, const std::string& name ) {
    std::ofstream fileout;
    fileout.open( path, std::ios::out );
    if ( not fileout.is_open() ) {
        PHOENIX::print::error( "Unable to open '" + path + "' for purpose '" + name + "' for writing!" );
        return;
    }
    if ( data.empty() )
        return;
    for ( std::size_t i = 0; i < data[0].size(); i++ ) {
        for ( std::size_t j = 0; j < data.size(); j++ ) {
            // Ragged columns are padded with NaN so every row has the same arity.
            if ( i < data[j].size() )
                fileout << std::setprecision( fileout_precision != -1 ? fileout_precision : 10 ) << data[j][i] << " ";
            else
                fileout << "NaN ";
        }
        fileout << "\n";
    }
    fileout.flush();
    fileout.close();
    PHOENIX::print::success( "Output " + std::to_string( data[0].size() ) + " columns to '" + path + "' - '" + name + "'" );
}

std::string PHOENIX::FileHandler::toPath( const std::string& name, const std::string& filetype ) {
    return outputPath + ( outputPath.back() == '/' ? "" : "/" ) + outputName + ( outputName.empty() ? "" : "_" ) + name + "." + filetype;
}

// Directory the history-matrix output lands in (files are written with the
// "matrices/history/" name prefix, so they end up in
// <outputPath>matrices/<batch>/history). Kept as a compatibility accessor.
std::string PHOENIX::FileHandler::historyOutputDir() const {
    return outputPath + "matrices/" + matricesBatch();
}

void PHOENIX::FileHandler::setMatricesBatch( const std::string& name ) {
    if ( name.empty() || name.find( '/' ) != std::string::npos || name.find( '\\' ) != std::string::npos
         || name == "." || name == ".." )
        throw std::runtime_error( "Invalid matrix batch name '" + name + "' (must be one path component)." );
    matrices_batch_ = name;
}

std::string PHOENIX::FileHandler::matricesBatch() const {
    if ( !matrices_batch_.empty() ) return matrices_batch_;
    const std::string base = outputPath + "matrices/";
    for ( int i = 0; i < 100000; i++ ) {
        char idx[32];
        std::snprintf( idx, sizeof( idx ), "batch_%03d", i );
        std::error_code ec;
        // A batch is taken when its directory does not exist or is empty.
        const std::string candidate = base + idx;
        if ( !std::filesystem::exists( candidate, ec ) ) {
            matrices_batch_ = idx;
            return matrices_batch_;
        }
        bool empty = true;
        for ( auto it = std::filesystem::directory_iterator( candidate, ec );
              !ec && it != std::filesystem::directory_iterator(); ++it ) {
            empty = false;
            break;
        }
        if ( ec || empty ) {
            matrices_batch_ = idx;
            return matrices_batch_;
        }
    }
    matrices_batch_ = "batch_999";
    return matrices_batch_;
}

std::string PHOENIX::FileHandler::matricesOutputPrefix( const std::string& sub ) const {
    // History frames sit directly in the batch folder (so a reader only has to
    // look one level down); the periodic full-matrix series gets its own
    // `series/` child to keep the two frame kinds apart.
    const std::string base = "matrices/" + matricesBatch() + "/";
    if ( sub.empty() || sub == "history" ) return base;
    return base + sub + "/";
}

std::string PHOENIX::FileHandler::matricesOutputDir( const std::string& sub ) const {
    return outputPath + matricesOutputPrefix( sub );
}

std::string PHOENIX::FileHandler::exportDir( ExportKind kind ) const {
    // outputPath is guaranteed to end with '/' by init(); normalise anyway so a
    // default-constructed FileHandler (test harnesses) still builds sane paths.
    const std::string base = ( outputPath.empty() || outputPath.back() == '/' ) ? outputPath
                                                                                : outputPath + "/";
    const char* sub = ( kind == ExportKind::Screenshot ) ? "screenshots"
                    : ( kind == ExportKind::Plot )       ? "plots"
                    :                                       "csv";
    const std::string dir = base + sub;
    // create_directories is idempotent and non-throwing with error_code, so the
    // laziness is one call; nothing is created until an export needs it.
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    return dir;
}

std::string PHOENIX::FileHandler::firstWriteError() const {
    std::lock_guard<std::mutex> lock( failureMutex );
    return firstWriteError_;
}

void PHOENIX::FileHandler::recordFailure( const std::string& name, const std::string& reason ) {
    bool newlyFailed = false;
    {
        std::lock_guard<std::mutex> lock( failureMutex );
        newlyFailed = reportedWriteFailures.insert( name ).second;
        if ( firstWriteError_.empty() ) firstWriteError_ = name + ": " + reason;
    }
    writeFailed_.store( true, std::memory_order_relaxed );
    // One line per file: a failed open is followed by the writer's own
    // "is not open" check, which must not log the same file twice.
    if ( newlyFailed )
        PHOENIX::print::error( "Cannot write matrix file '" + name + "': " + reason,
                               PHOENIX::print::Style::ColorText );
}

PHOENIX::FileHandler::OutputFile& PHOENIX::FileHandler::entryFor( const std::string& name ) {
    // ONE guarded lookup for the whole call. The map is shared by the write
    // workers and the main thread (scalar/times tables); the previous version
    // did two unguarded lookups, so a lost insert handed back a
    // default-constructed, unopened stream -- the 0-byte .npy files. Map nodes
    // are stable, so the returned reference survives later insertions.
    std::lock_guard<std::mutex> lock( filesMutex );
    const auto                  existing = files.find( name );
    if ( existing != files.end() ) return *existing->second;
    return *files.emplace( name, std::make_unique<OutputFile>() ).first->second;
}

void PHOENIX::FileHandler::openEntry( OutputFile& entry, const std::string& name, const std::string& filetype ) {
    const std::string           path   = toPath( name, filetype );
    const std::filesystem::path parent = std::filesystem::path( path ).parent_path();
    if ( !parent.empty() ) {
        try {
            std::filesystem::create_directories( parent );
        } catch ( const std::filesystem::filesystem_error& ) {
            // fall through -- the open below reports a real failure
        }
    }
    std::ios::openmode mode = std::ios::out | std::ios::trunc;
    if ( filetype == "npy" || filetype == "ash" ) mode |= std::ios::binary;
    entry.stream.clear();
    entry.stream.open( path, mode );
    if ( !entry.stream.is_open() )
        recordFailure( name, "could not open '" + path + "'" );
}

PHOENIX::FileHandler::OutputFile& PHOENIX::FileHandler::outputFile( const std::string& name, const std::string& filetype ) {
    OutputFile&                 entry = entryFor( name );
    std::lock_guard<std::mutex> lock( entry.mutex );
    if ( !entry.stream.is_open() ) openEntry( entry, name, filetype );
    return entry;
}

std::ofstream& PHOENIX::FileHandler::getFile( const std::string& name, const std::string& filetype ) {
    return outputFile( name, filetype ).stream;
}

