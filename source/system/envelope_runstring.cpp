/**
 * @file envelope_runstring.cpp
 * @brief Writing and reading of `--envelope` clauses.
 */

#include "system/envelope_runstring.hpp"

#include <exception>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "misc/commandline_io.hpp"

namespace PHOENIX::EnvelopeText {

namespace {

/**
 * @brief Joins slot names with `+`.
 * @param[in] slots [const std::vector<std::string>&] Slot names.
 * @return [std::string] The joint specification.
 */
std::string joinSlots( const std::vector<std::string>& slots ) {
    std::string spec;
    for ( const std::string& s : slots )
        spec += ( spec.empty() ? "" : "+" ) + s;
    return spec;
}

}

std::vector<std::string> splitSlots( const std::string& spec ) {
    std::vector<std::string> slots;
    std::size_t start = 0;
    while ( start <= spec.size() ) {
        const std::size_t plus = spec.find( '+', start );
        const std::string s = ( plus == std::string::npos ) ? spec.substr( start ) : spec.substr( start, plus - start );
        if ( !s.empty() ) slots.push_back( s );
        if ( plus == std::string::npos ) break;
        start = plus + 1;
    }
    return slots;
}

std::string clause( const Envelope& envelope, const std::vector<std::string>& slots ) {
    if ( slots.empty() ) return "";
    return envelope.toRunstring( joinSlots( slots ), true );
}

std::string clauses( const System::EnvelopeRegistry& registry ) {
    constexpr const char* kPlaceholder = "\x01";
    std::vector<std::string> bodies;
    std::vector<std::vector<std::string>> groups;
    std::vector<const Envelope*> owners;
    std::unordered_map<std::string, std::size_t> seen;
    for ( const System::EnvelopeSlot& s : registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        const std::string body = s.envelope->toRunstring( kPlaceholder, true );
        const auto it = seen.find( body );
        if ( it == seen.end() ) {
            seen.emplace( body, groups.size() );
            groups.push_back( { s.name } );
            owners.push_back( s.envelope );
        } else {
            groups[it->second].push_back( s.name );
        }
    }
    std::string out;
    for ( std::size_t g = 0; g < groups.size(); ++g )
        out += clause( *owners[g], groups[g] );
    return out;
}

void parseSlots( int argc, char** argv, System::EnvelopeRegistry& registry, const std::string& system_name ) {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<std::string>> blocks;

    for ( int i = 1; i < argc; ++i ) {
        const std::string tok = argv[i] ? argv[i] : "";
        if ( tok != "--envelope" ) continue;

        if ( i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '-' || argv[i + 1][0] == '\0' )
            throw std::runtime_error( "--envelope requires a declared slot name." );
        const std::vector<std::string> slots = splitSlots( argv[i + 1] );
        if ( slots.empty() )
            throw std::runtime_error( "--envelope requires a declared slot name." );

        for ( const std::string& slot : slots ) {
            if ( registry.find( slot ) < 0 ) {
                std::string names;
                for ( const System::EnvelopeSlot& e : registry.slots() )
                    names += ( names.empty() ? "" : ", " ) + e.name;
                throw std::runtime_error( "Unknown envelope slot '" + slot + "' for system '" + system_name +
                                          "'. Declared slots: " + ( names.empty() ? std::string( "(none)" ) : names ) + "." );
            }
            if ( blocks.find( slot ) == blocks.end() ) order.push_back( slot );
        }

        for ( const std::string& slot : slots ) {
            auto& toks = blocks[slot];
            toks.push_back( "--" + slot );
            for ( int j = i + 2; j < argc; ++j ) {
                const std::string t = argv[j] ? argv[j] : "";
                if ( t == "--envelope" ) break;
                toks.push_back( t );
            }
        }
        ++i;
    }

    for ( const std::string& slot : order ) {
        std::vector<std::string> storage;
        storage.push_back( "phoenix" );
        for ( const std::string& t : blocks[slot] ) storage.push_back( t );

        std::vector<char*> ptrs;
        ptrs.reserve( storage.size() );
        for ( std::string& s : storage ) ptrs.push_back( s.data() );

        Envelope parsed = Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, true );

        Envelope* target = registry.envelope( slot );
        if ( !target )
            throw std::runtime_error( "Envelope slot '" + slot + "' has no storage." );
        *target = std::move( parsed );
    }
}

bool parseClause( const std::string& text, std::vector<std::string>& slots, Envelope& out, std::string& error ) {
    slots.clear();
    std::vector<std::string> storage{ "phoenix" };
    std::istringstream lines( text );
    std::string line;
    std::string spec;
    while ( std::getline( lines, line ) ) {
        const std::vector<std::string> tokens = CLIO::tokenizeConfigLine( line );
        if ( tokens.empty() ) continue;
        if ( tokens[0] != "--envelope" || tokens.size() < 3 ) {
            error = "expected `--envelope <slot> <amp> <behaviour> ...`, got '" + line + "'";
            return false;
        }
        if ( spec.empty() ) {
            spec = tokens[1];
            slots = splitSlots( spec );
            if ( slots.empty() ) {
                error = "the clause names no slot";
                return false;
            }
        } else if ( tokens[1] != spec ) {
            error = "all lines of one envelope must name the same slots ('" + spec + "' and '" + tokens[1] + "')";
            return false;
        }
        storage.push_back( "--" + slots.front() );
        for ( std::size_t k = 2; k < tokens.size(); ++k ) storage.push_back( tokens[k] );
    }
    if ( slots.empty() ) {
        error = "the text holds no `--envelope` clause";
        return false;
    }
    std::vector<char*> ptrs;
    ptrs.reserve( storage.size() );
    for ( std::string& s : storage ) ptrs.push_back( s.data() );
    try {
        out = Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slots.front(), true );
    } catch ( const std::exception& e ) {
        error = e.what();
        return false;
    }
    if ( out.size() == 0 ) {
        error = "the clause holds no envelope term";
        return false;
    }
    return true;
}

}
