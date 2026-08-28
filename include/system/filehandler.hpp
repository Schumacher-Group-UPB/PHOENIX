#pragma once

#include <map>
#include <iomanip>
#include <filesystem>
#include <vector>
#include <string>
#include <queue>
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

    std::ofstream& getFile( const std::string& name, const std::string& filetype = "txt" );

    bool loadMatrixFromFile( const std::string& filepath, Type::complex* buffer ) const;
    bool loadMatrixFromFile( const std::string& filepath, Type::real* buffer ) const;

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
};

std::vector<char*> readConfigFromFile( int argc, char** argv );

} // namespace PHOENIX