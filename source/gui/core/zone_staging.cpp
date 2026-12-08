/**
 * @file zone_staging.cpp
 * @brief Parse, validation and allowed regions of the staged refinement zones.
 */

#ifdef SFML_RENDER

#include "gui/core/zone_staging.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <sstream>

#include "gui/core/launch_runstring.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Removes the `--zone` lines of a runstring.
 * @param[in] runstring [const std::string&] Runstring text, one clause per line.
 * @return [std::string] The runstring without the lines whose first token is `--zone`.
 */
std::string stripZoneLines( const std::string& runstring ) {
    std::string out;
    std::istringstream lines( runstring );
    for ( std::string line; std::getline( lines, line ); ) {
        const std::size_t start = line.find_first_not_of( " \t" );
        const bool zone = start != std::string::npos && line.compare( start, 6, "--zone" ) == 0 &&
                          ( line.size() == start + 6 || line[start + 6] == ' ' || line[start + 6] == '\t' || line[start + 6] == '\r' );
        if ( !zone ) out += line + "\n";
    }
    return out;
}

/**
 * @brief Parses zone text, reporting a failure as text.
 * @param[in] text [const std::string&] Zone text.
 * @param[out] zones [std::vector<Zones::Zone>&] Receives the zones; empty on failure.
 * @return [std::string] The error message, empty on success.
 */
std::string parseZoneText( const std::string& text, std::vector<Zones::Zone>& zones ) {
    zones.clear();
    try {
        zones = Zones::parseZoneLines( text );
    } catch ( const std::exception& e ) {
        zones.clear();
        return e.what();
    }
    return {};
}

}

void ZoneStaging::update( const std::string& composed, const std::string& text, const std::string& running_text, double now, bool immediate ) {
    const std::string key = stripZoneLines( composed );
    if ( key != context_key_ && ( immediate || now - context_checked_ >= kContextInterval ) ) {
        context_key_     = key;
        context_checked_ = now;
        context_error_.clear();
        context_ = parseLaunchParameters( key, context_error_ );
        if ( context_ ) {
            grid_           = context_->zoneGrid();
            const Zones::ZoneRules rules = context_->zoneRules();
            ring_           = Zones::ringWidth( rules.k_max, rules.stencil_radius );
            bytes_per_cell_ = context_->zoneBytesPerCell();
        } else {
            grid_           = {};
            ring_           = 0;
            bytes_per_cell_ = 0;
        }
        ++version_;
        check_pending_ = true;
        check_due_     = now + kSettleSeconds;
    }
    if ( running_text != running_text_ ) {
        running_text_ = running_text;
        parseZoneText( running_text, running_zones_ );
    }
    if ( text != text_ ) {
        text_       = text;
        text_error_ = parseZoneText( text, zones_ );
        ++version_;
        check_pending_ = true;
        check_due_     = now + kSettleSeconds;
    }
    if ( check_pending_ && !dragging && ( immediate || now >= check_due_ ) ) validate();
}

void ZoneStaging::validate() {
    check_pending_ = false;
    error_.clear();
    error_zone_ = -1;
    summary_.clear();
    if ( !text_error_.empty() ) {
        error_ = text_error_;
        return;
    }
    if ( !context_ ) return;
    try {
        context_->applyZones( zones_ );
        summary_ = context_->zoneSummary();
    } catch ( const Zones::ZoneError& e ) {
        error_      = e.what();
        error_zone_ = e.zone;
    } catch ( const std::exception& e ) {
        error_ = e.what();
    }
}

bool ZoneStaging::isRunning( const Zones::Zone& zone ) const {
    return std::find( running_zones_.begin(), running_zones_.end(), zone ) != running_zones_.end();
}

std::string ZoneStaging::zoneCost( const Zones::Zone& zone ) const {
    if ( !context_ ) return {};
    const long   s       = 1L << zone.level;
    const long   w       = zone.x1 - zone.x0, h = zone.y1 - zone.y0;
    const double mib     = double( Zones::zoneBlockCells( zone, ring_ ) ) * bytes_per_cell_ / ( 1024.0 * 1024.0 );
    char         buf[192];
    std::snprintf( buf, sizeof buf, "%ld x %ld base cells = %ld x %ld cells at x%ld, block with ring %.1f MiB, %ld steps per base step", w, h, w * s, h * s, s, mib,
                   s * s );
    return buf;
}

int ZoneStaging::substeps() const {
    int level = 0;
    for ( const Zones::Zone& z : zones_ ) level = std::max( level, z.level );
    return level > 0 ? 1 << ( 2 * level ) : 0;
}

bool ZoneStaging::levelAvailable( int level ) const {
    if ( level <= 1 ) return true;
    return std::any_of( zones_.begin(), zones_.end(), [&]( const Zones::Zone& z ) { return z.level == level - 1; } );
}

const Zones::AllowedRegion& ZoneStaging::allowed( int level ) {
    if ( regions_version_ != version_ ) {
        regions_.clear();
        regions_version_ = version_;
    }
    if ( regions_.size() < std::size_t( level ) ) regions_.resize( std::size_t( level ) );
    std::unique_ptr<Zones::AllowedRegion>& region = regions_[std::size_t( level - 1 )];
    if ( !region ) region = std::make_unique<Zones::AllowedRegion>( zones_, grid_, ring_, level );
    return *region;
}

bool ZoneStaging::generate( const Zones::ZoneRequest& request, Zones::ZoneResolution& result ) {
    if ( !context_ ) return false;
    result = context_->resolveZoneRequests( { request } );
    return true;
}

}

#endif
