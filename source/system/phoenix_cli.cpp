#include "system/phoenix_cli.hpp"

#include "system/definition/active_system.hpp"
#include "system/phoenix_project.hpp"
#include "misc/commandline_io.hpp"

#include <sstream>

namespace PHOENIX {

namespace {
// Tokenize a config.runstring exactly the way readConfigFromFile() flattens a
// config file (quote-aware, one " " line-separator token per line). This is the
// single tokenizer shared with the CLI/config/GUI paths.
std::vector<std::string> tokenizeRunstring( const std::string& runstring ) {
    return PHOENIX::CLIO::tokenizeRunstring( runstring );
}
} // namespace

std::string stripRunstringPaths( const std::string& runstring ) {
    // Drop output-location directives so a ported/cluster run writes where the
    // importing invocation says, not where the project was created. Both the
    // canonical spelling and every accepted alias are removed, together with an
    // absolute `--timeline` (the project's embedded timeline.json is used
    // instead), and the surviving tokens are re-quoted.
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
                ++i; // skip the directive's value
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

    // argv[0] is the (ignored) program name; find the --project block among the
    // rest. The whole thing is a single run directive, so once found, the verb
    // and everything until the next dash-prefixed token (or the " " line
    // separator) belongs to it.
    std::size_t idx = argv.size();
    for ( std::size_t i = 1; i < argv.size(); ++i ) {
        if ( argv[i] == "--project" ) {
            idx = i;
            break;
        }
    }
    if ( idx == argv.size() ) {
        // No directive: the SystemParameters argv is just argv[0] + the raw
        // tokens (nothing to drop or prepend).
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
        // M6.3: explicit suppression of the end-of-run .phoenix write. The
        // headless default is already no-export, but `none` lets a caller be
        // unambiguous and overrides any export implied elsewhere.
        directive.verb      = ProjectDirective::Verb::None;
        directive.no_export = true;
    } else {
        err = "--project: unknown verb '" + verb + "' (expected 'import', 'export' or 'none')";
        return false;
    }

    // Collect: the directive block tokens to drop, and the sub-keywords.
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
        // Optional path: the next token, unless it is a keyword, a dash flag, or
        // the line separator. Then optional `profile <config-only|config+state|full>`.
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

    // The caller's original tokens (minus the directive block): what the CLI
    // actually configured, used by the GUI to overlay precedence on a later
    // import. No import-prepend here.
    for ( std::size_t k = 0; k < argv.size(); ++k ) {
        bool dropped = false;
        for ( auto d : drop )
            if ( d == k ) {
                dropped = true;
                break;
            }
        if ( !dropped && k != 0 ) boot_tokens.push_back( argv[k] );
    }

    // Assemble the SystemParameters argv: argv[0] + (prepended import config
    // unless params excluded) + the remaining non-directive tokens.
    std::vector<std::string> result;
    result.push_back( argv[0] );

    if ( directive.verb == ProjectDirective::Verb::Import && !projectExcludes( directive, "params" ) ) {
        std::string runstring;
        if ( !PhoenixProject::readConfigRunstring( directive.file, runstring, err ) ) return false;

        // Register the project's embedded system definition under the `--system`
        // token so the SystemParameters built below reproduces the exact system,
        // even when its external file is absent on this machine. A project
        // without an embed falls back to name/file resolution.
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

        // Strip --path (and its value) and --config so an absolute output path
        // never survives into a ported run; the CLI supplies the output location.
        // stripRunstringPaths preserves the line structure the keyword blocks
        // rely on (tokenizeRunstring re-adds the " " sentinels).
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

} // namespace PHOENIX
