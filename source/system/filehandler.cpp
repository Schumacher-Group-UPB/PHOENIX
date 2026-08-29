#include "system/filehandler.hpp"
#include "misc/commandline_io.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/simple_binary.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include "omp.h"

// MARK: Constructor and Destructor

PHOENIX::FileHandler::FileHandler() : outputPath( "data" ), workspacePath( "data/" ), outputName( "" ), stopWorker( false ) {
    const auto max_threads = omp_get_max_threads();
    workerThreads.reserve( max_threads );
    std::cout << PHOENIX::CLIO::prettyPrint( "Creating FileHandler with " + std::to_string( max_threads ) + " worker threads...", PHOENIX::CLIO::Control::Info ) << std::endl;
    for ( int i = 0; i < max_threads; i++ ) workerThreads.emplace_back( &PHOENIX::FileHandler::processQueue, this );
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
    for ( auto& workerThread : workerThreads ) workerThread.join();
}

// MARK: Initializer

void PHOENIX::FileHandler::init( int argc, char** argv ) {
    int index = 0;
    // --workspace is the forward-looking spelling (the GUI calls this folder the
    // workspace); --path/--outputPath keep working unchanged -- every example,
    // notebook and baseline uses --path.
    if ( ( index = PHOENIX::CLIO::findInArgv( { "path", "workspace", "outputPath" }, argc, argv, 0, "--" ) ) != -1 )
        outputPath = PHOENIX::CLIO::getNextStringInput( argv, argc, "path", ++index );
    if ( outputPath.back() != '/' )
        outputPath += "/";
    // The workspace is whatever --path resolved to. useRunSubdirectory() may
    // later move outputPath into a subfolder of it; workspacePath never moves.
    workspacePath = outputPath;

    if ( ( index = PHOENIX::CLIO::findInArgv( "--name", argc, argv ) ) != -1 )
        outputName = PHOENIX::CLIO::getNextStringInput( argv, argc, "name", ++index );

    // Filetype
    if ( ( index = PHOENIX::CLIO::findInArgv( { "of", "outputFileType" }, argc, argv, 0, "--" ) ) != -1 ) {
        outputFiletype = PHOENIX::CLIO::getNextStringInput( argv, argc, "outputFileType", ++index );
    }
    if ( outputFiletype == "phoenix" ) {
        outputFiletype = "ash";
    }
    if ( outputFiletype == "numpy" ) {
        outputFiletype = "npy";
    }
    if ( outputFiletype == "text" ) {
        outputFiletype = "txt";
    }
    if ( outputFiletype == "matlab" ) {
        outputFiletype = "mat";
    }
    if ( outputFiletype != "ash" && outputFiletype != "npy" && outputFiletype != "txt"  && outputFiletype != "mat" ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Invalid output file type '" + outputFiletype + "'. Defaulting to 'txt'...", PHOENIX::CLIO::Control::Warning ) << std::endl;
        outputFiletype = "txt";
    }
    std::cout << PHOENIX::CLIO::prettyPrint( "Output file type set to '" + outputFiletype + "'", PHOENIX::CLIO::Control::Info ) << std::endl;

    // Verbose output flag
    if ( PHOENIX::CLIO::findInArgv( "-verboseIO", argc, argv ) != -1 ) {
        outputLog = true;
    }  

    // Creating output directory.
    try {
        std::filesystem::create_directories( outputPath );
        std::cout << PHOENIX::CLIO::prettyPrint( "Successfully created directory '" + outputPath + "'", PHOENIX::CLIO::Control::Info ) << std::endl;
    } catch ( std::filesystem::filesystem_error& e ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Error creating directory '" + outputPath + "'", PHOENIX::CLIO::Control::FullError ) << std::endl;
    }

    // Create timeoutput subdirectory if --historyMatrix is passed.
    if ( PHOENIX::CLIO::findInArgv( { "historyMatrix", "hm" }, argc, argv, 0, "--" ) != -1 ) {
        try {
            std::filesystem::create_directories( outputPath + "timeoutput" );
            std::cout << PHOENIX::CLIO::prettyPrint( "Successfully created sub-directory '" + outputPath + "timeoutput'", PHOENIX::CLIO::Control::Info ) << std::endl;
        } catch ( std::filesystem::filesystem_error& e ) {
            std::cout << PHOENIX::CLIO::prettyPrint( "Error creating directory '" + outputPath + "timeoutput'", PHOENIX::CLIO::Control::FullError ) << std::endl;
        }
    }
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
            std::cout << PHOENIX::CLIO::prettyPrint( "Could not create run directory '" + candidate + "'; writing into '" + workspacePath + "'", PHOENIX::CLIO::Control::Warning ) << std::endl;
            outputPath = workspacePath;
            return outputPath;
        }
        outputPath = candidate;
        std::cout << PHOENIX::CLIO::prettyPrint( "Run output directory: '" + outputPath + "'", PHOENIX::CLIO::Control::Info ) << std::endl;
        return outputPath;
    }
    outputPath = workspacePath;
    return outputPath;
}

// MARK: Asynchronous Matrix output Queue

void PHOENIX::FileHandler::waitForCompletion() {
    std::unique_lock<std::mutex> lock( queueMutex );
    std::cout << PHOENIX::CLIO::prettyPrint( "Waiting for FileHandler to finish, " + std::to_string( matrixQueue.size() ) + " items left in queue...", PHOENIX::CLIO::Control::Info ) << std::endl;
    completionCondition.wait( lock, [this] { return matrixQueue.empty(); } );
}

void PHOENIX::FileHandler::queueComplexMatrix( const Type::host_vector<Type::complex>& matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out ) {
    {
        std::lock_guard<std::mutex> lock( queueMutex );
        matrixQueue.emplace( QueueItem<Type::complex>( matrix, N_c, N_r, col_start, col_stop, row_start, row_stop, increment, header, out ) );
    }
    queueCondition.notify_all();
}

void PHOENIX::FileHandler::queueRealMatrix( const Type::host_vector<Type::real>& matrix, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out ) {
    {
        std::lock_guard<std::mutex> lock( queueMutex );
        matrixQueue.emplace( QueueItem<Type::real>( matrix, N_c, N_r, col_start, col_stop, row_start, row_stop, increment, header, out ) );
    }
    queueCondition.notify_all();
}

void PHOENIX::FileHandler::processQueue() {
    while ( true ) {
        PHOENIX::FileHandler::QueueItem<Type::complex> complexItem;
        PHOENIX::FileHandler::QueueItem<Type::real> realItem;
        bool isComplex = false;
        // Get next queue item
        {
            std::unique_lock<std::mutex> lock( queueMutex );
            queueCondition.wait( lock, [this] { return !matrixQueue.empty() || stopWorker; } );

            if ( stopWorker && matrixQueue.empty() ) {
                completionCondition.notify_all();
                return;
            }

            if ( std::holds_alternative<PHOENIX::FileHandler::QueueItem<Type::complex>>( matrixQueue.front() ) ) {
                complexItem = std::move( std::get<PHOENIX::FileHandler::QueueItem<Type::complex>>( matrixQueue.front() ) );
                isComplex = true;
            } else {
                realItem = std::move( std::get<PHOENIX::FileHandler::QueueItem<Type::real>>( matrixQueue.front() ) );
            }
            matrixQueue.pop();
        }

        // Process Queue Item
        if ( isComplex ) {
            outputMatrixToFile( complexItem.matrix.data(), complexItem.start_c, complexItem.end_c, complexItem.start_r, complexItem.end_r, complexItem.N_c, complexItem.N_r, complexItem.increment, complexItem.header, complexItem.fpath );
        } else {
            outputMatrixToFile( realItem.matrix.data(), realItem.start_c, realItem.end_c, realItem.start_r, realItem.end_r, realItem.N_c, realItem.N_r, realItem.increment, realItem.header, realItem.fpath );
        }

        // After processing, check if queue is empty and notify waiting threads
        {
            std::lock_guard<std::mutex> lock( queueMutex );
            if ( matrixQueue.empty() ) {
                completionCondition.notify_all();
            }
        }
    }
}

// MARK: Asynchronous Matrix read Queue (GUI history browsing)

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

        // Fresh job.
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
    std::ifstream filein;
    filein.open( filepath, std::ios::in );
    std::istringstream inputstring;
    std::string line;
    int i = 0;
    Type::real re, im;
    if ( not filein.is_open() ) {
#pragma omp critical
        std::cout << PHOENIX::CLIO::prettyPrint( "Unable to load '" + filepath + "'", PHOENIX::CLIO::Control::FullWarning ) << std::endl;
        return false;
    }
    // Header
    getline( filein, line );
    inputstring = std::istringstream( line );
    // Read SIZE Nx Ny sLx sLy dx dy
    Type::uint32 N_c, N_r;
    inputstring >> line >> line >> N_c >> N_r;
    Type::uint32 N = N_c * N_r;
    while ( getline( filein, line ) ) {
        inputstring = std::istringstream( line );
        // If the line is empty or starts with "#", skip it.
        if ( line.size() < 1 || line[0] == '#' )
            continue;
        if ( i < N )
            while ( inputstring >> re ) {
                buffer[i] = Type::complex( Type::real( re ), 0 );
                i++;
            }
        else
            while ( inputstring >> im ) {
                buffer[i - N] = Type::complex( Math::real( buffer[i - N] ), Type::real( im ) );
                i++;
            }
    }
    filein.close();
    std::cout << PHOENIX::CLIO::prettyPrint( "Loaded " + std::to_string( i ) + " elements from '" + filepath + "'", PHOENIX::CLIO::Control::Success ) << std::endl;
    return true;
}

bool PHOENIX::FileHandler::loadMatrixFromFile( const std::string& filepath, Type::real* buffer ) const {
    std::ifstream filein;
    filein.open( filepath, std::ios::in );
    std::istringstream inputstring;
    std::string line;
    int i = 0;
    Type::real val;
    if ( not filein.is_open() ) {
#pragma omp critical
        std::cout << PHOENIX::CLIO::prettyPrint( "Unable to load '" + filepath + "'", PHOENIX::CLIO::Control::FullWarning ) << std::endl;
        return false;
    }

    // Header
    getline( filein, line );
    inputstring = std::istringstream( line );
    // Read SIZE Nx Ny sLx sLy dx dy
    Type::uint32 N_c, N_r;
    inputstring >> line >> line >> N_c >> N_r;
    while ( getline( filein, line ) ) {
        // If the line is empty or starts with "#", skip it.
        if ( line.size() < 1 || line[0] == '#' )
            continue;
        while ( inputstring >> val ) {
            buffer[i] = Type::real( val );
            i++;
        }
    }
    filein.close();
    std::cout << PHOENIX::CLIO::prettyPrint( "Loaded " + std::to_string( i ) + " elements from '" + filepath + "'", PHOENIX::CLIO::Control::Success ) << std::endl;
    return true;
}

void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name ) {
    if ( !out.is_open() ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "File '" + name + "' is not open! Cannot output matrix to file!", PHOENIX::CLIO::Control::Error ) << std::endl;
        return;
    }

    // The written submatrix is subsampled by `increment`, so its dimensions are
    // the region size divided by the step (the header/shape must match the data).
    increment = std::max<Type::uint32>( 1, increment );
    const Type::uint32 sub_cols = ( col_stop - col_start ) / increment;
    const Type::uint32 sub_rows = ( row_stop - row_start ) / increment;

    // Python npy format
    if ( outputFiletype == "npy" ) {
        std::vector<Type::complex> submatrix;
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                submatrix.push_back( buffer[index] );
            }
        }
        PHOENIX::Output::save_binary( out, "NUMPY", submatrix, sub_rows, sub_cols, true );
        out.flush();
        out.close();
    }

    // PHOENIX binary format
    if ( outputFiletype == "ash" ) {
        std::vector<Type::complex> submatrix;
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                submatrix.push_back( buffer[index] );
            }
        }
        PHOENIX::Output::save_binary( out, "PHOENIX", submatrix, sub_rows, sub_cols, true );
        out.flush();
        out.close();
    }

    // Matlab format
    if ( outputFiletype == "mat" ) {
        std::vector<Type::complex> submatrix;
        for ( int i = row_start; i < row_stop; i += increment ) { 
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                submatrix.push_back( buffer[index] );
            } 
        }
        PHOENIX::Output::save_matlab4_complex( out, "mat", submatrix, sub_rows, sub_cols );
        out.flush();
        out.close();
    }

    // .txt format 
    if ( outputFiletype == "txt" ) {
        out << "# SIZE " << sub_cols << " " << sub_rows << " " << header << " :: PHOENIX_ MATRIX\n";
        std::stringstream output_buffer;
        if ( fileout_precision != -1 )
            output_buffer << std::setprecision( fileout_precision );
        // Real
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                output_buffer << Math::real( buffer[index] ) << " ";
            }
            output_buffer << "\n";
        }
        // Imag
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                output_buffer << Math::imag( buffer[index] ) << " ";
            }
            output_buffer << "\n";
        }
        out << output_buffer.str();
        out.flush();
        out.close();
    }

    if ( outputLog ) {
#pragma omp critical
        std::cout << PHOENIX::CLIO::prettyPrint( "Output " + std::to_string( sub_rows * sub_cols ) + " elements to '" + toPath( name, outputFiletype ) + "'.", PHOENIX::CLIO::Control::Success ) << std::endl;
    }
}

void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out ) {
    auto& file = getFile( out, outputFiletype );
    outputMatrixToFile( buffer, col_start, col_stop, row_start, row_stop, N_c, N_r, increment, header, file, out );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out ) {
    auto& file = getFile( out, outputFiletype );
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, file, out );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::complex* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, std::ofstream& out, const std::string& name ) {
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, out, name );
}

void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, std::ofstream& out, const std::string& name ) {
    if ( !out.is_open() ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "File '" + name + "' is not open! Cannot output matrix to file!", PHOENIX::CLIO::Control::Error ) << std::endl;
        return;
    }

    increment = std::max<Type::uint32>( 1, increment );
    const Type::uint32 sub_cols = ( col_stop - col_start ) / increment;
    const Type::uint32 sub_rows = ( row_stop - row_start ) / increment;

    // Python npy format
    if ( outputFiletype == "npy" ) {
        std::vector<Type::real> submatrix;
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                submatrix.push_back( buffer[index] );
            }
        }
        PHOENIX::Output::save_binary( out, "NUMPY", submatrix, sub_rows, sub_cols );
        out.flush();
        out.close();
    }

    // PHOENIX binary format
    if ( outputFiletype == "ash" ) {
        std::vector<Type::complex> submatrix;
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                submatrix.push_back( buffer[index] );
            }
        }
        PHOENIX::Output::save_binary( out, "PHOENIX", submatrix, sub_rows, sub_cols );
        out.flush();
        out.close();
    }

    // Matlab format
    if ( outputFiletype == "mat" ) {
        std::vector<Type::real> submatrix;
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                submatrix.push_back( buffer[index] );
            }
        }
        PHOENIX::Output::save_matlab4( out, "mat", submatrix, sub_rows, sub_cols );
        out.flush();
        out.close();
    }

    // .txt format
    if ( outputFiletype == "txt" ) {
        out << "# SIZE " << sub_cols << " " << sub_rows << " " << header << " :: PHOENIX_ MATRIX\n";
        std::stringstream output_buffer;
        if ( fileout_precision != -1 )
            output_buffer << std::setprecision( fileout_precision );
        // Real
        for ( int i = row_start; i < row_stop; i += increment ) {
            for ( int j = col_start; j < col_stop; j += increment ) {
                auto index = j + i * N_c;
                output_buffer << buffer[index] << " ";
            }
            output_buffer << "\n";
        }
        out << output_buffer.str();
        out.flush();
        out.close();
    }
    if ( outputLog ) {
#pragma omp critical
        std::cout << PHOENIX::CLIO::prettyPrint( "Output " + std::to_string( ( row_stop - row_start ) * ( col_stop - col_start ) / increment ) + " elements to '" + toPath( name, outputFiletype ) + "'.", PHOENIX::CLIO::Control::Success ) << std::endl;
    }
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, Type::uint32 col_start, Type::uint32 col_stop, Type::uint32 row_start, Type::uint32 row_stop, const Type::uint32 N_c, const Type::uint32 N_r, Type::uint32 increment, const Header& header, const std::string& out ) {
    auto& file = getFile( out, outputFiletype );
    outputMatrixToFile( buffer, col_start, col_stop, row_start, row_stop, N_c, N_r, increment, header, file, out );
}
void PHOENIX::FileHandler::outputMatrixToFile( const Type::real* buffer, const Type::uint32 N_c, const Type::uint32 N_r, const Header& header, const std::string& out ) {
    auto& file = getFile( out, outputFiletype );
    outputMatrixToFile( buffer, 0, N_c, 0, N_r, N_c, N_r, 1.0, header, file, out );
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
        std::cout << PHOENIX::CLIO::prettyPrint( "Unable to load '" + path + "' for purpose '" + name + "'", PHOENIX::CLIO::Control::FullWarning ) << std::endl;
        return data;
    }
    while ( getline( filein, line ) ) {
        // If the line is empty or starts with "#", skip it.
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
    std::cout << PHOENIX::CLIO::prettyPrint( "Loaded " + std::to_string( data.size() ) + " columns from '" + path + "' for purpose: '" + name + "'", PHOENIX::CLIO::Control::Success ) << std::endl;
    return data;
}

void PHOENIX::FileHandler::outputListToFile( const std::string& path, std::vector<std::vector<Type::real>>& data, const std::string& name ) {
    std::ofstream fileout;
    fileout.open( path, std::ios::out );
    if ( not fileout.is_open() ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Unable to open '" + path + "' for purpose '" + name + "' for writing!", PHOENIX::CLIO::Control::Error ) << std::endl;
        return;
    }
    for ( Type::uint32 i = 0; i < data[0].size(); i++ ) {
        for ( Type::uint32 j = 0; j < data.size(); j++ ) {
            if ( j >= data.size() )
                fileout << "NaN ";
            continue;
            fileout << std::setprecision( fileout_precision != -1 ? fileout_precision : 10 ) << data[j][i] << " ";
        }
        fileout << "\n";
    }
    fileout.flush();
    fileout.close();
    std::cout << PHOENIX::CLIO::prettyPrint( "Output " + std::to_string( data[0].size() ) + " columns to '" + path + "' - '" + name + "'", PHOENIX::CLIO::Control::Success ) << std::endl;
}

std::string PHOENIX::FileHandler::toPath( const std::string& name, const std::string& filetype ) {
    return outputPath + ( outputPath.back() == '/' ? "" : "/" ) + outputName + ( outputName.empty() ? "" : "_" ) + name + "." + filetype;
}

// Directory the history-matrix output lands in (files are written with the
// "timeoutput/" name prefix, so they end up in <outputPath>[outputName_]timeoutput).
std::string PHOENIX::FileHandler::historyOutputDir() const {
    return outputPath + outputName + ( outputName.empty() ? "" : "_" ) + "timeoutput";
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

std::ofstream& PHOENIX::FileHandler::getFile( const std::string& name, const std::string& filetype ) {
    if ( files.find( name ) == files.end() ) {
        const std::string path = toPath( name, filetype );
        // Ensure the target directory exists. History output can be enabled at
        // runtime (GUI/config/timeline) after startup, when no subdirectory was
        // created yet — without this the open fails ("File is not open").
        const std::filesystem::path parent = std::filesystem::path( path ).parent_path();
        if ( !parent.empty() ) {
            try {
                std::filesystem::create_directories( parent );
            } catch ( const std::filesystem::filesystem_error& ) {
                // fall through — the open below will fail loudly if it's really broken
            }
        }
        if ( filetype == "npy" || filetype == "mat" )
            files[name] = std::ofstream( path, std::ios::binary );
        else
            files[name] = std::ofstream( path );
    }
    return files[name];
}