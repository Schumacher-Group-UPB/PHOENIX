#include "system/phoenix_cli.hpp"

#include "system/phoenix_project.hpp"

#include <sstream>

namespace PHOENIX {

namespace {
// Tokenize a config.runstring exactly the way readConfigFromFile() flattens a
// config file: whitespace-split each line, and push one " " line-separator token
// per line (the keyword blocks --jit/--autotune/--debug rely on it).
std::vector<std::string> tokenizeRunstring( const std::string& runstring ) {
    std::vector<std::string> tokens;
    std::istringstream       lines( runstring );
    std::string              line;
    while ( std::getline( lines, line ) ) {
        std::istringstream iss( line );
        std::string        word;
        while ( iss >> word ) {
            if ( word[0] == '#' ) break;
            tokens.push_back( word );
        }
        tokens.push_back( " " );
    }
    return tokens;
}
} // namespace

bool applyLoadDirective( std::vector<std::string>& argv, LoadDirective& directive, std::string& err ) {
    directive = LoadDirective{};

    // argv[0] is the (ignored) program name; find the --load block among the rest.
    std::size_t idx = argv.size();
    for ( std::size_t i = 1; i < argv.size(); ++i ) {
        if ( argv[i] == "--load" ) {
            idx = i;
            break;
        }
    }
    if ( idx == argv.size() ) return true; // no directive

    if ( idx + 1 >= argv.size() || argv[idx + 1] == " " || argv[idx + 1].empty() ) {
        err = "--load requires a .phoenix file argument";
        return false;
    }
    directive.present = true;
    directive.file    = argv[idx + 1];

    // Collect the sub-keywords + their tokens, and mark every directive index to
    // drop. Keywords stop at the next dash-prefixed token (or the " " line
    // separator that a config-file-sourced --load would carry).
    std::vector<std::size_t> drop = { idx, idx + 1 };
    std::size_t              i   = idx + 2;
    while ( i < argv.size() ) {
        const std::string& tok = argv[i];
        if ( tok == "resume" ) {
            directive.replay = false;
            drop.push_back( i++ );
        } else if ( tok == "replay" ) {
            directive.replay = true;
            drop.push_back( i++ );
        } else if ( tok == "exclude" ) {
            drop.push_back( i++ );
            while ( i < argv.size() && argv[i][0] != '-' && argv[i] != " " ) {
                directive.exclude.push_back( argv[i] );
                drop.push_back( i++ );
            }
        } else {
            break;
        }
    }

    // Assemble: argv[0] + (prepended runstring unless params excluded) + every
    // original token that is not part of the directive block.
    std::vector<std::string> result;
    result.push_back( argv[0] );

    const bool exclude_params = loadExcludes( directive, "params" );
    if ( !exclude_params ) {
        std::string runstring;
        if ( !PhoenixProject::readConfigRunstring( directive.file, runstring, err ) ) return false;

        // Strip --path (and its value) so an absolute output path never survives
        // into a ported run (D-A2-10). The CLI supplies the output location.
        auto tokens = tokenizeRunstring( runstring );
        for ( std::size_t t = 0; t < tokens.size(); ++t ) {
            if ( tokens[t] == "--path" ) {
                ++t;                         // drop the value
                continue;
            }
            if ( tokens[t] != "--config" ) result.push_back( tokens[t] );
        }
    }

    for ( std::size_t i = 0; i < argv.size(); ++i ) {
        bool dropped = false;
        for ( auto d : drop )
            if ( d == i ) {
                dropped = true;
                break;
            }
        if ( !dropped ) result.push_back( argv[i] );
    }

    argv.swap( result );
    return true;
}

} // namespace PHOENIX
