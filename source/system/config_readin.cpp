#include <filesystem>
#include <cstring>
#include "system/filehandler.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"

std::vector<char*> PHOENIX::readConfigFromFile( int argc, char** argv ) {
    int index = 0;
    std::string config = "";

    std::vector<char*> buffer;
    for ( int i = 0; i < argc; i++ ) {
        buffer.push_back( argv[i] );
    }

    if ( ( index = PHOENIX::CLIO::findInArgv( "--config", argc, argv ) ) == -1 )
        return buffer;

    while ( ( config = PHOENIX::CLIO::getNextStringInput( argv, argc, "config", ++index ) ) != "" ) {
        PHOENIX::print::info( "Reading configs from file: '" + config + "'", PHOENIX::print::Style::Secondary );

        // If config file exists, read all lines, split all lines and store them in the argv array
        if ( not std::filesystem::exists( config ) ) {
            PHOENIX::print::warn( "Config file '" + config + "' does not exist. Skipping.", PHOENIX::print::Style::ColorText );
            return buffer;
        }

        std::ifstream file( config );
        std::string line;
        while ( std::getline( file, line ) ) {
            std::istringstream iss( line );
            std::string word;
            while ( iss >> word ) {
                if ( word[0] == '#' )
                    break;
                buffer.push_back( strdup( word.c_str() ) );
            }
            buffer.push_back( strdup( " " ) );
        }
    }

    return buffer;
}