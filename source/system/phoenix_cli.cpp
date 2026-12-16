/**
 * @file phoenix_cli.cpp
 * @brief Applies the `--project` directive and rewrites the runstring it imports.
 */

#include "system/phoenix_cli.hpp"

#include "system/definition/active_system.hpp"
#include "system/phoenix_project.hpp"
#include "misc/commandline_io.hpp"

#include <sstream>

namespace PHOENIX {

namespace {

/**
 * @brief Forwards to the shared config-file tokenizer.
 * One tokenizer for the CLI, config and GUI paths keeps a saved runstring
 * splitting exactly as a config file does.
 * @param[in] runstring [const std::string&] Whole runstring, possibly spanning several lines.
 * @return [std::vector<std::string>] Argv-style tokens, with a " " token between lines.
 */
std::vector<std::string> tokenizeRunstring( const std::string& runstring ) {
    return PHOENIX::CLIO::tokenizeRunstring( runstring );
}

}

std::string stripRunstringPaths( const std::string& runstring ) {
    std::ostringstream out;
    std::istringstream lines( runstring );
    std::string        line;
    bool               first_line = true;
    while ( std::getline( lines, line ) ) {
        if ( !first_line ) out << '\n';
        first_line = false;

        std::vector<std::string> keep;
        std::vector<std::string> toks = PHOENIX::CLIO::tokenizeConfigLine( line );
        for ( std::size_t i = 0; i < toks.size(); ++i ) {
            const std::string& word = toks[i];
            if ( word == "--path" || word == "--workspace" || word == "--outputPath"
                 || word == "--config" || word == "--timeline" ) {
                ++i;
                continue;
            }
            keep.push_back( word );
        }
        for ( std::size_t k = 0; k < keep.size(); ++k ) {
            if ( k ) out << ' ';
            out << PHOENIX::CLIO::quoteArg( keep[k] );
        }
    }
    return out.str();
}

bool applyProjectDirective( std::vector<std::string>& argv, ProjectDirective& directive,
                            std::vector<std::string>& boot_tokens, std::string& err ) {
    directive = ProjectDirective{};
    boot_tokens.clear();

    std::size_t idx = argv.size();
    for ( std::size_t i = 1; i < argv.size(); ++i ) {
        if ( argv[i] == "--project" ) {
            idx = i;
            break;
        }
    }
    if ( idx == argv.size() ) {
        boot_tokens = std::vector<std::string>( argv.begin() + ( argv.empty() ? 0 : 1 ), argv.end() );
        return true;
    }

    if ( idx + 1 >= argv.size() || argv[idx + 1] == " " || argv[idx + 1].empty() ) {
        err = "--project requires a verb: `import <file>`, `export [<path> [profile <p>]]` or `none`";
        return false;
    }
    const std::string verb = argv[idx + 1];
    if ( verb == "import" ) directive.verb = ProjectDirective::Verb::Import;
    else if ( verb == "export" ) directive.verb = ProjectDirective::Verb::Export;
    else if ( verb == "none" ) {
        directive.verb      = ProjectDirective::Verb::None;
        directive.no_export = true;
    } else {
        err = "--project: unknown verb '" + verb + "' (expected 'import', 'export' or 'none')";
        return false;
    }

    std::vector<std::size_t> drop = { idx, idx + 1 };
    std::size_t              i   = idx + 2;

    if ( directive.verb == ProjectDirective::Verb::Import ) {
        if ( i >= argv.size() || argv[i] == " " || argv[i].empty() || argv[i][0] == '-' ) {
            err = "--project import requires a .phoenix file argument";
            return false;
        }
        directive.file = argv[i];
        drop.push_back( i++ );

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
    } else if ( directive.verb == ProjectDirective::Verb::Export ) {
        if ( i < argv.size() && argv[i] != " " && argv[i][0] != '-' && argv[i] != "profile" ) {
            directive.export_path = argv[i];
            drop.push_back( i++ );
        }
        if ( i < argv.size() && argv[i] == "profile" ) {
            drop.push_back( i++ );
            if ( i < argv.size() && argv[i] != " " && argv[i][0] != '-' ) {
                const std::string p = argv[i];
                if ( p == "config-only" ) directive.export_profile = PhoenixProfile::ConfigOnly;
                else if ( p == "config+state" ) directive.export_profile = PhoenixProfile::ConfigState;
                else if ( p == "full" ) directive.export_profile = PhoenixProfile::Full;
                else {
                    err = "--project export: unknown profile '" + p +
                          "' (expected 'config-only', 'config+state' or 'full')";
                    return false;
                }
                drop.push_back( i++ );
            }
        }
    }

    for ( std::size_t k = 0; k < argv.size(); ++k ) {
        bool dropped = false;
        for ( auto d : drop )
            if ( d == k ) {
                dropped = true;
                break;
            }
        if ( !dropped && k != 0 ) boot_tokens.push_back( argv[k] );
    }

    std::vector<std::string> result;
    result.push_back( argv[0] );

    if ( directive.verb == ProjectDirective::Verb::Import && !projectExcludes( directive, "params" ) ) {
        std::string runstring;
        if ( !PhoenixProject::readConfigRunstring( directive.file, runstring, err ) ) return false;

        std::string sys_name, sys_text;
        if ( !PhoenixProject::readSystemDefinition( directive.file, sys_name, sys_text, err ) ) return false;
        if ( !sys_text.empty() ) {
            const std::string key = sys_name.empty() ? std::string() : sys_name;
            std::string reg_err;
            if ( key.empty() || !System::registerSystemText( key, sys_text, reg_err ) ) {
                err = reg_err.empty() ? "project has an embedded system definition but no system name" : reg_err;
                return false;
            }
        }

        for ( const auto& t : tokenizeRunstring( stripRunstringPaths( runstring ) ) )
            result.push_back( t );
    }

    for ( std::size_t k = 1; k < argv.size(); ++k ) {
        bool dropped = false;
        for ( auto d : drop )
            if ( d == k ) {
                dropped = true;
                break;
            }
        if ( !dropped ) result.push_back( argv[k] );
    }

    argv.swap( result );
    return true;
}

}
