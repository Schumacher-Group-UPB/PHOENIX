/**
 * @file filehandler_test.cpp
 * @brief Pins the asynchronous matrix writer's concurrency safety and its failure reporting.
 */

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "misc/matrix_io.hpp"
#include "system/filehandler.hpp"

using namespace PHOENIX;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

namespace {

/**
 * @brief Recreates an empty scratch directory for one case.
  * @return [std::filesystem::path] Path of the scratch directory.
 */
std::filesystem::path testDir() {
    const auto dir = std::filesystem::temp_directory_path() / "phoenix_filehandler_test";
    std::filesystem::remove_all( dir );
    std::filesystem::create_directories( dir );
    return dir;
}

/**
 * @brief A small complex matrix whose first element encodes @p tag so a write can be traced.
 * @param[in] cols [Type::uint32] Number of columns.
 * @param[in] rows [Type::uint32] Number of rows.
 * @param[in] tag [int] Value encoded in the first element.
  * @return [Type::host_vector<Type::complex>] The matrix data, row-major.
 */
Type::host_vector<Type::complex> makeMatrix( Type::uint32 cols, Type::uint32 rows, int tag ) {
    Type::host_vector<Type::complex> data( (std::size_t)cols * rows );
    for ( std::size_t i = 0; i < data.size(); ++i )
        data[i] = Type::complex( double( tag ) + double( i ) * 1e-3, -double( tag ) );
    data[0] = Type::complex( double( tag ), 0.0 );
    return data;
}

/**
 * @brief Loads a written matrix back, reporting the reader's error on failure.
 * @param[in] path [const std::filesystem::path&] Matrix file to read.
 * @param[out] out [Output::MatrixData&] Receives the loaded matrix.
  * @return [bool] True when the matrix was read; @p out holds it only then.
 */
bool loadMatrix( const std::filesystem::path& path, Output::MatrixData& out ) {
    std::string error;
    if ( !Output::readMatrixFile( path.string(), out, error ) ) {
        std::printf( "  readMatrixFile(%s): %s\n", path.string().c_str(), error.c_str() );
        return false;
    }
    return true;
}

/**
 * @brief Pins that every queued write lands as a parsable, non-empty file with its own values.
 */
void testConcurrentWrites() {
    std::printf( "-- concurrent writes from many producer threads --\n" );

    const std::filesystem::path dir = testDir();
    FileHandler                 fh;
    fh.outputPath     = dir.string() + "/";
    fh.outputFiletype = "npy";

    constexpr int kThreads     = 8;
    constexpr int kPerThread   = 40;
    const Type::uint32 cols    = 7;
    const Type::uint32 rows    = 5;

    std::atomic<int> finished{ 0 };
    std::vector<std::thread> producers;
    producers.reserve( kThreads );
    for ( int t = 0; t < kThreads; ++t ) {
        producers.emplace_back( [&, t] {
            for ( int k = 0; k < kPerThread; ++k ) {
                const int tag = t * kPerThread + k + 1;
                fh.queueComplexMatrix( makeMatrix( cols, rows, tag ), 0, cols, 0, rows,
                                       cols, rows, 1, FileHandler::Header(), "m_" + std::to_string( tag ) );
            }
            ++finished;
        } );
    }

    for ( int i = 0; i < 200; ++i ) {
        auto& table = fh.getFile( "scalar", "txt" );
        table << "row " << i << "\n";
    }
    fh.getFile( "scalar", "txt" ).close();

    for ( auto& producer : producers ) producer.join();
    fh.waitForCompletion();

    CHECK( finished.load() == kThreads, "all producer threads ran" );
    CHECK( !fh.hadWriteError(), "no write was reported as failed" );
    if ( fh.hadWriteError() )
        std::printf( "  first reported failure: %s\n", fh.firstWriteError().c_str() );

    int checked = 0;
    for ( int t = 0; t < kThreads; ++t ) {
        for ( int k = 0; k < kPerThread; ++k ) {
            const int tag  = t * kPerThread + k + 1;
            const auto file = dir / ( "m_" + std::to_string( tag ) + ".npy" );

            CHECK( std::filesystem::is_regular_file( file ), "matrix file exists" );
            const auto size = std::filesystem::is_regular_file( file ) ? std::filesystem::file_size( file ) : 0;
            CHECK( size > 128, "matrix file is not empty" );

            Output::MatrixData back;
            if ( !loadMatrix( file, back ) ) {
                CHECK( false, "matrix file parses" );
                continue;
            }
            CHECK( back.cols == cols && back.rows == rows, "matrix shape round-trips" );
            CHECK( back.complex, "matrix stayed complex" );
            if ( back.cdata.size() == (std::size_t)cols * rows )
                CHECK( back.cdata[0] == Type::complex( double( tag ), 0.0 ), "matrix payload belongs to its file" );
            ++checked;
        }
    }
    CHECK( checked == kThreads * kPerThread, "every queued matrix was verified" );

    const auto scalar = dir / "scalar.txt";
    CHECK( std::filesystem::is_regular_file( scalar ), "scalar table exists" );
    CHECK( std::filesystem::is_regular_file( scalar ) ? std::filesystem::file_size( scalar ) > 0 : false,
           "scalar table is not empty" );
}

/**
 * @brief Pins that repeated writes to one name leave exactly one intact matrix.
 */
void testSameNameWrites() {
    std::printf( "-- repeated writes to one name --\n" );

    const std::filesystem::path dir = testDir();
    FileHandler                 fh;
    fh.outputPath     = dir.string() + "/";
    fh.outputFiletype = "npy";

    const Type::uint32 cols = 6;
    const Type::uint32 rows = 4;
    constexpr int      kWrites = 16;
    for ( int i = 0; i < kWrites; ++i )
        fh.queueComplexMatrix( makeMatrix( cols, rows, i + 1 ), 0, cols, 0, rows, cols, rows, 1,
                               FileHandler::Header(), "shared" );
    fh.waitForCompletion();

    CHECK( !fh.hadWriteError(), "repeated writes report no failure" );

    Output::MatrixData back;
    CHECK( loadMatrix( dir / "shared.npy", back ), "shared matrix parses" );
    CHECK( back.cols == cols && back.rows == rows, "shared matrix keeps its shape" );
    CHECK( back.cdata.size() == (std::size_t)cols * rows, "shared matrix holds exactly one payload" );
}

/**
 * @brief Pins that a write which cannot open its file is recorded with a reason.
 */
void testFailureIsReported() {
    std::printf( "-- failed open is reported --\n" );

    const std::filesystem::path dir = testDir();
    FileHandler                 fh;
    fh.outputPath     = dir.string() + "/";
    fh.outputFiletype = "npy";

    std::filesystem::create_directories( dir / "blocked.npy" );

    fh.queueComplexMatrix( makeMatrix( 3, 3, 7 ), 0, 3, 0, 3, 3, 3, 1, FileHandler::Header(), "blocked" );
    fh.waitForCompletion();

    CHECK( fh.hadWriteError(), "the failed open is recorded" );
    CHECK( !fh.firstWriteError().empty(), "the failure carries a reason" );
}

}

/**
 * @brief Runs the writer cases and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testConcurrentWrites();
    testSameNameWrites();
    testFailureIsReported();

    std::printf( "\n%d check(s), %d failure(s)\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
